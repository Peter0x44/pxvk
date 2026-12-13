#include "fatbin.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace pxvk::fatbin {
namespace {

constexpr std::uint32_t kMagic = 0xBA55ED50u;
// Entry header versions: 0x101 (CUDA 5+; CUDA 5.5 compresses with zlib, later
// ones with LZ4), 0x100 (CUDA 4.x; longer headers
// that append the source file name, and no compression).
constexpr std::uint16_t kFileVersion = 0x101;
constexpr std::uint16_t kFileVersionCuda4 = 0x100;
constexpr std::uint16_t kKindPtx = 1;
constexpr std::uint64_t kFlagZlib = 0x1000;
constexpr std::uint64_t kFlagLz4 = 0x2000;
constexpr std::uint64_t kFlagZstd = 0x8000;
constexpr std::size_t kMaxBytes = 64u * 1024u * 1024u;

#pragma pack(push, 1)
struct Header {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t header_size;
    std::uint64_t files_size;
};
struct FileHeader {
    std::uint16_t kind;
    std::uint16_t version;
    std::uint32_t header_size;
    std::uint32_t payload_size;
    std::uint32_t unknown0;
    std::uint32_t compressed_size;
    std::uint32_t unknown1;
    std::uint32_t unknown2;
    std::uint32_t sm_version;
    std::uint32_t bit_width;
    std::uint32_t unknown3;
    std::uint64_t flags;
    std::uint64_t unknown5;
    std::uint64_t uncompressed_size;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 16, "fatbin header layout");
static_assert(sizeof(FileHeader) == 64, "fatbin file header layout");

std::string lz4_block(const unsigned char *src, std::size_t size, std::size_t expected)
{
    std::string out;
    out.reserve(expected);
    std::size_t pos = 0;
    auto length = [&](std::size_t base) {
        if (base != 15) return base;
        unsigned char extension = 255;
        while (extension == 255) {
            if (pos >= size) throw std::runtime_error("truncated LZ4 length");
            extension = src[pos++];
            base += extension;
            if (base > expected) throw std::runtime_error("invalid LZ4 length");
        }
        return base;
    };
    while (pos < size) {
        const unsigned char token = src[pos++];
        const std::size_t literals = length(token >> 4);
        if (pos + literals > size || out.size() + literals > expected)
            throw std::runtime_error("invalid LZ4 literal run");
        out.append(reinterpret_cast<const char *>(src + pos), literals);
        pos += literals;
        if (pos == size) break;
        if (pos + 2 > size) throw std::runtime_error("truncated LZ4 match offset");
        const std::size_t offset = src[pos] | (src[pos + 1] << 8);
        pos += 2;
        if (offset == 0 || offset > out.size()) throw std::runtime_error("invalid LZ4 match offset");
        const std::size_t match = length(token & 15u) + 4;
        if (out.size() + match > expected) throw std::runtime_error("invalid LZ4 match length");
        for (std::size_t i = 0; i < match; ++i) out.push_back(out[out.size() - offset]);
    }
    if (out.size() != expected) throw std::runtime_error("LZ4 size mismatch");
    return out;
}

// Inflates a zlib stream (RFC 1950, 1951) that must give `expected` bytes.
class Inflate {
public:
    Inflate(const unsigned char *src, std::size_t size, std::size_t expected) : src_(src), size_(size), expected_(expected) {}

    std::string run()
    {
        if (size_ < 2 || (src_[0] & 15) != 8 || (src_[0] * 256 + src_[1]) % 31 != 0 || (src_[1] & 32) != 0)
            throw std::runtime_error("invalid zlib header");
        pos_ = 2;
        out_.reserve(expected_);
        for (bool last = false; !last;) {
            last = bits(1) != 0;
            switch (bits(2)) {
            case 0: stored(); break;
            case 1: fixed(); break;
            case 2: dynamic(); break;
            default: throw std::runtime_error("invalid deflate block");
            }
        }
        if (out_.size() != expected_) throw std::runtime_error("zlib size mismatch");
        return std::move(out_);
    }

private:
    // Canonical Huffman code: the number of codes of each length, and the
    // symbols in code order.
    struct Code {
        std::uint16_t count[16] = {};
        std::uint16_t symbol[288] = {};
    };

    unsigned bits(int n)
    {
        while (held_ < n) {
            if (pos_ >= size_) throw std::runtime_error("truncated deflate data");
            buffer_ |= static_cast<std::uint32_t>(src_[pos_++]) << held_;
            held_ += 8;
        }
        const unsigned value = buffer_ & ((1u << n) - 1u);
        buffer_ >>= n;
        held_ -= n;
        return value;
    }

    static Code code(const unsigned char *lengths, int n)
    {
        Code c;
        for (int i = 0; i < n; ++i) ++c.count[lengths[i]];
        c.count[0] = 0;
        std::uint16_t next[16] = {};
        int left = 1;
        for (int length = 1; length < 16; ++length) {
            left = left * 2 - c.count[length];
            if (left < 0) throw std::runtime_error("invalid Huffman code");
            next[length] = static_cast<std::uint16_t>(next[length - 1] + c.count[length - 1]);
        }
        for (int i = 0; i < n; ++i)
            if (lengths[i]) c.symbol[next[lengths[i]]++] = static_cast<std::uint16_t>(i);
        return c;
    }

    int decode(const Code &c)
    {
        int value = 0, first = 0, index = 0;
        for (int length = 1; length < 16; ++length) {
            value |= static_cast<int>(bits(1));
            const int count = c.count[length];
            if (value - count < first) return c.symbol[index + (value - first)];
            index += count;
            first = (first + count) << 1;
            value <<= 1;
        }
        throw std::runtime_error("invalid Huffman symbol");
    }

    void stored()
    {
        buffer_ = 0; // the rest of the current byte
        held_ = 0;
        if (size_ - pos_ < 4) throw std::runtime_error("truncated deflate data");
        const std::size_t length = src_[pos_] | (src_[pos_ + 1] << 8);
        const std::size_t check = src_[pos_ + 2] | (src_[pos_ + 3] << 8);
        pos_ += 4;
        if (length != (~check & 0xffff) || length > size_ - pos_ || length > expected_ - out_.size())
            throw std::runtime_error("invalid stored deflate block");
        out_.append(reinterpret_cast<const char *>(src_ + pos_), length);
        pos_ += length;
    }

    void fixed()
    {
        unsigned char lengths[288];
        for (int i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        unsigned char distances[30];
        std::memset(distances, 5, sizeof(distances));
        compressed(code(lengths, 288), code(distances, 30));
    }

    void dynamic()
    {
        static const unsigned char order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        const int literals = static_cast<int>(bits(5)) + 257;
        const int distances = static_cast<int>(bits(5)) + 1;
        const int codes = static_cast<int>(bits(4)) + 4;
        if (literals > 286 || distances > 30) throw std::runtime_error("invalid deflate code lengths");
        unsigned char lengths[320] = {};
        for (int i = 0; i < codes; ++i) lengths[order[i]] = static_cast<unsigned char>(bits(3));
        const Code meta = code(lengths, 19);
        std::memset(lengths, 0, sizeof(lengths));
        for (int i = 0; i < literals + distances;) {
            const int symbol = decode(meta);
            if (symbol < 16) {
                lengths[i++] = static_cast<unsigned char>(symbol);
                continue;
            }
            if (symbol == 16 && i == 0) throw std::runtime_error("invalid deflate code lengths");
            const unsigned char value = symbol == 16 ? lengths[i - 1] : 0;
            const int repeat = symbol == 16 ? 3 + static_cast<int>(bits(2)) : symbol == 17 ? 3 + static_cast<int>(bits(3))
                                                                                          : 11 + static_cast<int>(bits(7));
            if (i + repeat > literals + distances) throw std::runtime_error("invalid deflate code lengths");
            std::memset(lengths + i, value, static_cast<std::size_t>(repeat));
            i += repeat;
        }
        compressed(code(lengths, literals), code(lengths + literals, distances));
    }

    void compressed(const Code &literals, const Code &distances)
    {
        static const std::uint16_t length_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static const unsigned char length_bits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                                      2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static const std::uint16_t distance_base[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                                        33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                                        1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static const unsigned char distance_bits[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                                        6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
        for (;;) {
            int symbol = decode(literals);
            if (symbol == 256) return;
            if (symbol < 256) {
                if (out_.size() >= expected_) throw std::runtime_error("zlib size mismatch");
                out_.push_back(static_cast<char>(symbol));
                continue;
            }
            symbol -= 257;
            if (symbol >= 29) throw std::runtime_error("invalid deflate length");
            const std::size_t length = length_base[symbol] + bits(length_bits[symbol]);
            const int d = decode(distances);
            if (d >= 30) throw std::runtime_error("invalid deflate distance");
            const std::size_t distance = distance_base[d] + bits(distance_bits[d]);
            if (distance > out_.size()) throw std::runtime_error("invalid deflate distance");
            if (length > expected_ - out_.size()) throw std::runtime_error("zlib size mismatch");
            for (std::size_t i = 0; i < length; ++i) out_.push_back(out_[out_.size() - distance]);
        }
    }

    const unsigned char *src_;
    std::size_t size_, expected_, pos_ = 0;
    std::uint32_t buffer_ = 0;
    int held_ = 0;
    std::string out_;
};

} // namespace

std::size_t container_size(const void *data)
{
    Header header;
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != kMagic || header.version != 1 || header.header_size < sizeof(Header) ||
        header.files_size > kMaxBytes)
        return 0;
    return header.header_size + static_cast<std::size_t>(header.files_size);
}

std::vector<PtxPayload> extract_ptx(const void *data, std::size_t size)
{
    const auto *bytes = static_cast<const unsigned char *>(data);
    if (size < sizeof(Header)) throw std::runtime_error("truncated fatbin header");
    const std::size_t total = container_size(data);
    if (total == 0 || total > size) throw std::runtime_error("invalid fatbin header");
    Header header;
    std::memcpy(&header, bytes, sizeof(header));
    std::vector<PtxPayload> out;
    // Header fields are untrusted 32-bit values and size_t is 32 bits in the
    // x86 runtime: do the bounds arithmetic in 64 bits so it cannot wrap.
    std::uint64_t offset = header.header_size;
    while (offset + sizeof(FileHeader) <= total) {
        FileHeader file;
        std::memcpy(&file, bytes + offset, sizeof(file));
        const bool cuda4 = file.version == kFileVersionCuda4;
        if (cuda4) file.compressed_size = 0, file.flags = 0;
        const std::uint64_t stored = std::max<std::uint64_t>(file.payload_size, file.compressed_size);
        const std::uint64_t payload = offset + file.header_size;
        if ((file.version != kFileVersion && !cuda4) || file.header_size < sizeof(FileHeader) ||
            payload + stored > total)
            throw std::runtime_error("invalid fatbin file header");
        if (file.kind == kKindPtx) {
            PtxPayload ptx;
            ptx.sm_version = file.sm_version;
            if (file.flags & kFlagZstd) throw std::runtime_error("Zstd-compressed PTX is unsupported");
            if (file.flags & kFlagLz4) {
                if (file.uncompressed_size > kMaxBytes || file.compressed_size > stored)
                    throw std::runtime_error("invalid compressed PTX size");
                ptx.text = lz4_block(bytes + payload, static_cast<std::size_t>(file.compressed_size),
                                     static_cast<std::size_t>(file.uncompressed_size));
            } else if (file.flags & kFlagZlib) {
                // compressed_size is 0: the payload is the stream, padded.
                if (file.uncompressed_size > kMaxBytes) throw std::runtime_error("invalid compressed PTX size");
                ptx.text = Inflate(bytes + payload, static_cast<std::size_t>(file.payload_size),
                                   static_cast<std::size_t>(file.uncompressed_size)).run();
            } else {
                ptx.text.assign(reinterpret_cast<const char *>(bytes + payload),
                                static_cast<std::size_t>(file.payload_size));
            }
            while (!ptx.text.empty() && ptx.text.back() == '\0') ptx.text.pop_back();
            if (ptx.text.empty()) throw std::runtime_error("empty PTX payload");
            out.push_back(std::move(ptx));
        }
        offset = payload + stored;
    }
    return out;
}

} // namespace pxvk::fatbin

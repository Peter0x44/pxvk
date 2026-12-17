// pxvk-replay: differential replay of native CUDA kernel captures on Vulkan.
//
//   pxvk-replay [--device N] [--no-native-ftz] [--time N] [--verbose]
//               [--mismatches] [--native-rerun] <capture-dir> [capture-ordinal...]
//
// Each capture (see tools/nvcuda-trace/src/capture.c) is replayed with the
// exact native memory image, parameters, texture bindings and module global
// addresses. The resulting memory is compared with the native result:
//   exact     words identical to native
//   close     differing words within 4 ULP when read as fp32
//   wrong     everything else (--verbose prints the first few); wrong_int
//             counts those that look like integers (zero exponent field),
//             which approximation differences cannot explain
// --mismatches prints every differing word with its grade. --native-rerun
// grades native's last repeat of the launch instead of pxvk's result.
// Lists and numbers that depend on the order threads arrive in are sorted
// first where a kernel is known to make them (sort_unordered_lists).
//
// 64-bit captures: pxvk's addresses are the low 32 bits of native ones, so
// all allocations must share one 4 GiB window. Module globals are moved behind
// them (kernels reach globals only through the symbol table).
// Native texture object handles where the kernel loads a 64-bit value from a
// parameter or module global are replaced by pxvk's (texture_object() in compiler.h).
// CUDA arrays are moved behind the allocations too, and the handles of
// texture and surface objects on them replaced (array_object()). They are
// compared like other memory, with ULPs of half floats in half-float arrays.
//
// Captures with native reruns (PXVK_CAPTURE_RERUNS: .after2, .after3, ...,
// the pages that differ from .after)
// also report native_varies: the words on which native disagrees with itself.
// Such a word is "varying" instead of wrong when pxvk is no further from a
// native result than native's results are from each other.
#include "compiler.h"
#include "device.h"
#include "fatbin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Region {
    std::uint32_t address;
    std::vector<std::uint8_t> bytes;
};

struct Capture {
    std::string kernel;
    unsigned fatbin = 0, frame = 0;
    double native_gpu_ms = -1; // PXVK_CAPTURE_TIME, the tracer's best native run
    std::uint32_t grid[3] = {1, 1, 1}, block[3] = {1, 1, 1}, shared = 0;
    std::vector<std::uint8_t> params;
    std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> globals; // name -> base,size
    struct Tex {
        std::uint32_t base, bytes;
        int format, components;
    };
    std::map<std::string, Tex> textures;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> allocations;

    // 64-bit captures: the allocations' common upper half, the globals moved
    // next to them, and pxvk's value for each native texture object.
    bool wide = false;
    std::uint32_t upper = 0;
    struct Moved {
        std::uint64_t base, size;
        std::uint32_t to;
    };
    std::vector<Moved> moved;
    std::map<std::uint64_t, std::uint64_t> texture_objects, surface_objects;
    std::map<std::string, std::uint64_t> array_textures; // texture references on arrays
    std::vector<std::pair<std::uint32_t, std::uint32_t>> half_arrays; // address, size

    bool is_half(std::uint64_t at) const
    {
        for (const auto &a : half_arrays)
            if (at >= a.first && at - a.first < a.second) return true;
        return false;
    }

    std::uint32_t address(std::uint64_t native) const
    {
        for (const Moved &m : moved)
            if (native >= m.base && native - m.base < m.size) return m.to + static_cast<std::uint32_t>(native - m.base);
        if (native >> 32 != upper) throw std::runtime_error("captured memory spans more than one 4 GiB window");
        return static_cast<std::uint32_t>(native);
    }

    // Where the kernel reads 64-bit values from parameters and module globals:
    // native handles are small integers (1, 2, ...), so a texture object can
    // only be told from other data by how it is read.
    // Surface objects are numbered separately, so a value used by suld or
    // sust is looked up among them.
    std::vector<std::uint32_t> wide_params;  // offsets
    std::vector<std::uint32_t> wide_globals; // addresses

    static void replace_object(const std::map<std::uint64_t, std::uint64_t> &objects, std::vector<std::uint8_t> &data,
                               std::uint64_t offset)
    {
        std::uint64_t value;
        if (offset + 8 > data.size()) return;
        std::memcpy(&value, data.data() + offset, 8);
        const auto found = objects.find(value);
        if (found != objects.end()) std::memcpy(data.data() + offset, &found->second, 8);
    }
    void replace_texture_object(std::vector<std::uint8_t> &data, std::uint64_t offset) const
    {
        replace_object(texture_objects, data, offset);
    }

    // Finds wide_params and wide_globals, and replaces the handles in params.
    void find_texture_objects(const pxvk::ptx::Function &f)
    {
        if (texture_objects.empty() && surface_objects.empty()) return;
        std::set<std::string> surfaces; // registers
        for (const auto &statement : f.body) {
            const auto &inst = statement.inst;
            if (statement.is_label || (inst.op != "suld" && inst.op != "sust")) continue;
            const auto &operand = inst.operands.at(inst.op == "sust" ? 0 : 1);
            if (!operand.elems.empty()) surfaces.insert(operand.elems[0].name);
        }
        std::vector<std::uint32_t> surface_params;
        std::map<std::string, std::uint32_t> param_offsets;
        std::uint32_t offset = 0;
        for (const auto &p : f.params) {
            const std::uint32_t align = p.align ? p.align : std::max(p.type.bits / 8, 1);
            offset = (offset + align - 1) / align * align;
            param_offsets[p.name] = offset;
            offset += p.size_bytes();
        }
        for (const auto &statement : f.body) {
            const auto &inst = statement.inst;
            if (statement.is_label || inst.op != "ld" || inst.mods.empty() || inst.operands.size() != 2) continue;
            const std::string &type = inst.mods.back();
            const auto &from = inst.operands[1];
            if ((type != "u64" && type != "b64" && type != "s64") || from.base != pxvk::ptx::Operand::Base::symbol) continue;
            const unsigned count = inst.has("v4") ? 4 : inst.has("v2") ? 2 : 1;
            for (unsigned n = 0; n < count; ++n) {
                const auto at = static_cast<std::uint32_t>(from.imm) + 8 * n;
                if (const auto param = param_offsets.find(from.name); inst.has("param") && param != param_offsets.end()) {
                    const auto &to = count == 1 ? inst.operands[0] : inst.operands[0].elems.at(n);
                    (surfaces.count(to.name) ? surface_params : wide_params).push_back(param->second + at);
                }
                else if (const auto global = globals.find(from.name); global != globals.end())
                    wide_globals.push_back(global->second.first + at);
            }
        }
        std::sort(wide_params.begin(), wide_params.end());
        wide_params.erase(std::unique(wide_params.begin(), wide_params.end()), wide_params.end());
        std::sort(wide_globals.begin(), wide_globals.end());
        wide_globals.erase(std::unique(wide_globals.begin(), wide_globals.end()), wide_globals.end());
        std::sort(surface_params.begin(), surface_params.end());
        surface_params.erase(std::unique(surface_params.begin(), surface_params.end()), surface_params.end());
        for (const std::uint32_t at : surface_params)
            if (std::binary_search(wide_params.begin(), wide_params.end(), at))
                throw std::runtime_error("parameter used both as a surface object and otherwise");
        for (const std::uint32_t at : wide_params) replace_texture_object(params, at);
        for (const std::uint32_t at : surface_params) replace_object(surface_objects, params, at);
    }
};

std::vector<Region> read_sparse(const fs::path &path, const Capture &c)
{
    std::vector<Region> out;
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.filename().string());
    for (;;) {
        std::uint64_t header[2];
        if (c.wide) {
            if (!in.read(reinterpret_cast<char *>(header), 16)) break;
        } else {
            std::uint32_t narrow[2];
            if (!in.read(reinterpret_cast<char *>(narrow), 8)) break;
            header[0] = narrow[0];
            header[1] = narrow[1];
        }
        if (header[1] > UINT32_MAX) throw std::runtime_error("corrupt memory image");
        Region r;
        r.address = c.address(header[0]);
        r.bytes.resize(static_cast<std::size_t>(header[1]));
        if (!in.read(reinterpret_cast<char *>(r.bytes.data()), static_cast<std::streamsize>(header[1])))
            throw std::runtime_error("truncated memory image");
        for (const std::uint32_t at : c.wide_globals)
            if (at >= r.address) c.replace_texture_object(r.bytes, at - r.address);
        out.push_back(std::move(r));
    }
    return out;
}

Capture read_meta(const fs::path &path)
{
    Capture c;
    std::ifstream in(path);
    std::string line;
    struct Range {
        std::uint64_t base, size;
    };
    std::vector<Range> allocations;
    std::map<std::string, Range> globals;
    struct Object {
        std::uint64_t handle, base, bytes;
        int components;
    };
    std::vector<Object> objects, surfaces;
    struct Array {
        std::uint64_t base;
        std::uint32_t width, height, depth;
        int format;
        unsigned channels;

        bool half() const { return format == 0x10; }
        std::uint64_t bytes() const { return std::uint64_t{width} * channels * (half() ? 2 : 4) * height * depth; }
    };
    std::vector<Array> arrays;
    std::map<std::string, std::uint64_t> texture_bases;
    const auto hex64 = [](const std::string &text) { return std::stoull(text, nullptr, 16); };
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string key;
        s >> key;
        if (key == "pointer_bits") {
            int bits = 0;
            s >> bits;
            c.wide = bits == 64;
        } else if (key == "kernel") s >> c.kernel;
        else if (key == "fatbin") s >> c.fatbin;
        else if (key == "frame") s >> c.frame;
        else if (key == "native_gpu_ms") s >> c.native_gpu_ms;
        else if (key == "grid") s >> c.grid[0] >> c.grid[1] >> c.grid[2];
        else if (key == "block") s >> c.block[0] >> c.block[1] >> c.block[2];
        else if (key == "shared") s >> c.shared;
        else if (key == "params") {
            std::string hex;
            s >> hex;
            for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
                c.params.push_back(static_cast<std::uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
        } else if (key == "global") {
            std::string name, base;
            std::uint64_t size;
            s >> name >> base >> size;
            globals[name] = {hex64(base), size};
        } else if (key == "texref") {
            std::string name, base;
            Capture::Tex t{};
            s >> name >> base >> t.bytes >> t.format >> t.components;
            t.base = static_cast<std::uint32_t>(hex64(base));
            c.textures[name] = t;
            texture_bases[name] = hex64(base);
        } else if (key == "array") {
            std::string base;
            Array a{};
            s >> base >> a.width >> a.height >> a.depth >> a.format >> a.channels;
            a.base = hex64(base);
            a.height = std::max(a.height, 1u);
            a.depth = std::max(a.depth, 1u);
            if (a.format != 0x03 && a.format != 0x0a && a.format != 0x20 && a.format != 0x10)
                throw std::runtime_error("unsupported array format " + std::to_string(a.format));
            arrays.push_back(a);
        } else if (key == "surfobj") {
            std::string handle, base;
            s >> handle >> base;
            surfaces.push_back({hex64(handle), hex64(base), 0, 0});
        } else if (key == "texobj") {
            std::string handle, base;
            Object o{};
            int format = 0;
            s >> handle >> base >> o.bytes >> format >> o.components;
            o.handle = hex64(handle);
            o.base = hex64(base);
            // texture_object() holds 32-bit components (u32, s32, float).
            if ((format == 0x03 || format == 0x0a || format == 0x20 || format == 0x10) && o.components > 0)
                objects.push_back(o);
        } else if (key == "allocation") {
            std::string base;
            std::uint64_t size;
            s >> base >> size;
            allocations.push_back({hex64(base), size});
        }
    }
    if (!allocations.empty()) c.upper = static_cast<std::uint32_t>(allocations.front().base >> 32);
    std::uint64_t end = 0x10000;
    for (const Range &a : allocations) {
        c.allocations.push_back({c.address(a.base), static_cast<std::uint32_t>(a.size)});
        c.address(a.base + a.size - 1);
        end = std::max(end, (a.base & 0xffffffffu) + a.size);
    }
    for (const auto &g : globals) {
        const Range &range = g.second;
        if (c.wide && range.size != 0) {
            end = (end + 255) & ~std::uint64_t(255);
            c.moved.push_back({range.base, range.size, static_cast<std::uint32_t>(end)});
            end += range.size;
            if (end > UINT32_MAX) throw std::runtime_error("no room for module globals after the allocations");
        }
        c.globals[g.first] = {c.address(range.base), static_cast<std::uint32_t>(range.size)};
    }
    // pxvk's own captures give the arrays' real addresses, inside allocations.
    std::map<std::uint64_t, std::uint64_t> array_objects;
    for (const Array &a : arrays) {
        std::uint32_t address = static_cast<std::uint32_t>(a.base);
        if (a.base >> 32 != c.upper) {
            end = (end + pxvk::ptx::kArrayAlignment - 1) & ~std::uint64_t(pxvk::ptx::kArrayAlignment - 1);
            address = static_cast<std::uint32_t>(end);
            c.moved.push_back({a.base, a.bytes(), address});
            c.allocations.push_back({address, static_cast<std::uint32_t>(a.bytes())});
            end += a.bytes();
            if (end > UINT32_MAX) throw std::runtime_error("no room for arrays after the allocations");
        }
        if (a.half()) c.half_arrays.push_back({address, static_cast<std::uint32_t>(a.bytes())});
        array_objects[a.base] = pxvk::ptx::array_object(address, a.width, a.height, a.depth, a.half(), a.channels);
    }
    for (const auto &t : texture_bases)
        if (const auto found = array_objects.find(t.second); found != array_objects.end())
            c.array_textures[t.first] = found->second;
    for (const Object &o : surfaces)
        if (const auto found = array_objects.find(o.base); found != array_objects.end())
            c.surface_objects[o.handle] = found->second;
    for (const Object &o : objects)
        if (const auto found = array_objects.find(o.base); found != array_objects.end())
            c.texture_objects[o.handle] = found->second;
        // An object on memory outside the window cannot belong to this module's live data.
        else if (o.base >> 32 == c.upper)
            c.texture_objects[o.handle] = pxvk::ptx::texture_object(
                static_cast<std::uint32_t>(o.base),
                static_cast<std::uint32_t>(o.bytes / (4u * static_cast<unsigned>(o.components))),
                static_cast<std::uint32_t>(o.components));
    return c;
}

int ulp_distance(std::uint32_t a, std::uint32_t b)
{
    float fa, fb;
    std::memcpy(&fa, &a, 4);
    std::memcpy(&fb, &b, 4);
    if (std::isnan(fa) || std::isnan(fb) || std::isinf(fa) || std::isinf(fb)) return 1 << 30;
    auto ordered = [](std::uint32_t v) -> std::int64_t {
        return (v & 0x80000000u) ? -static_cast<std::int64_t>(v & 0x7fffffffu) : static_cast<std::int64_t>(v);
    };
    const std::int64_t d = std::llabs(ordered(a) - ordered(b));
    return d > (1 << 30) ? (1 << 30) : static_cast<int>(d);
}

// PhysX 3's CreateParticleShapesIncremental_MultiStage_4 puts every particle
// in the list of its cell, at the position an atomic counter gives. Sorts the
// lists as below. It visits the particles whose flags (parameter 2) have bit 0
// but not bit 4: parameter 6 is their cells, 4 where each cell's list starts
// (12 bytes per cell), 5 the lists, 7 the counters, which count down.
void sort_particle_lists(const Capture &c, std::uint64_t lo, std::vector<std::uint8_t> &image)
{
    if (c.kernel != "CreateParticleShapesIncremental_MultiStage_4") return;
    if (c.params.size() != 64) throw std::runtime_error("unexpected MultiStage_4 parameters");
    const auto pointer = [&](std::size_t offset) {
        std::uint64_t value;
        std::memcpy(&value, c.params.data() + offset, 8);
        return c.address(value) - lo;
    };
    const auto word = [&](std::uint64_t at) {
        std::uint32_t value;
        if (at + 4 > image.size()) throw std::runtime_error("MultiStage_4 data outside captured memory");
        std::memcpy(&value, image.data() + at, 4);
        return value;
    };
    std::uint32_t particles;
    std::memcpy(&particles, c.params.data() + 24, 4);
    std::map<std::uint32_t, std::uint32_t> members; // cell -> particles in it
    for (std::uint32_t i = 0; i < particles; ++i)
        if ((word(pointer(16) + 4ull * i) & 17) == 1) ++members[word(pointer(48) + 4ull * i)];
    for (const auto &[cell, count] : members) {
        const std::uint64_t first = std::uint64_t{word(pointer(32) + 12ull * cell)} + word(pointer(56) + 4ull * cell);
        const std::uint64_t list = pointer(40) + 4 * first;
        if (list + 4ull * count > image.size()) continue; // the image before the launch: counters not yet down
        std::vector<std::uint32_t> entries(count);
        std::memcpy(entries.data(), image.data() + list, 4ull * count);
        std::sort(entries.begin(), entries.end());
        std::memcpy(image.data() + list, entries.data(), 4ull * count);
    }
}

// TurbulenceFS numbers the blocks of its sparse grid in the order threads
// arrive, also with an atomic counter. One array gives each block's number and
// another the block of each number, both as ~(x | y << 8 | z << 16). Which
// blocks have a number is determined. This checks that the two arrays agree,
// then replaces the numbers: all ones for a block that has one, and the list
// of blocks sorted. A block whose number leads elsewhere keeps it, and so
// differs from native.
void sort_block_numbers(const Capture &c, std::uint64_t lo, std::vector<std::uint8_t> &image)
{
    if (c.kernel.rfind("TurbulenceFS_dynamicGridCrudeAlloc", 0) != 0) return;
    if (c.params.size() != 488) throw std::runtime_error("unexpected CrudeAlloc parameters");
    struct Grid {
        std::uint64_t address, size[3];
        std::uint64_t at(std::uint32_t block) const
        {
            const std::uint64_t x = block & 255, y = block >> 8 & 255, z = block >> 16 & 255;
            return x < size[0] && y < size[1] && z < size[2] ? address + 4 * ((z * size[1] + y) * size[0] + x) : UINT64_MAX;
        }
    };
    // The grid structure is parameter 5, at 24; its surface objects are
    // pxvk's array objects by now (ptx::array_object).
    const auto grid = [&](std::size_t offset) {
        std::uint64_t object;
        std::memcpy(&object, c.params.data() + 24 + offset, 8);
        const Grid g{(object & 0xffffff00u) - lo, {object >> 32 & 2047, object >> 43 & 2047, object >> 54}};
        if ((object & 63) != 2 || g.address + 4 * g.size[0] * g.size[1] * g.size[2] > image.size())
            throw std::runtime_error("unexpected CrudeAlloc arrays");
        return g;
    };
    const Grid numbers = grid(328), blocks = grid(336);
    const auto word = [&](std::uint64_t at) {
        std::uint32_t value;
        std::memcpy(&value, image.data() + at, 4);
        return value;
    };
    for (std::uint32_t z = 0; z < numbers.size[2]; ++z)
        for (std::uint32_t y = 0; y < numbers.size[1]; ++y)
            for (std::uint32_t x = 0; x < numbers.size[0]; ++x) {
                const std::uint32_t block = x | y << 8 | z << 16;
                const std::uint32_t number = word(numbers.at(block));
                if (number == 0) continue;
                const std::uint64_t listed = blocks.at(~number);
                if (listed == UINT64_MAX || word(listed) != ~block) continue;
                std::memset(image.data() + numbers.at(block), 0xff, 4);
            }
    std::vector<std::uint32_t> list(static_cast<std::size_t>(blocks.size[0] * blocks.size[1] * blocks.size[2]));
    std::memcpy(list.data(), image.data() + blocks.address, list.size() * 4);
    std::sort(list.begin(), list.end());
    std::memcpy(image.data() + blocks.address, list.data(), list.size() * 4);
}

// FleX's RasterizeConvexGrid appends each convex to the list of every grid
// cell it covers, at the position an atomic counter gives: the members of a
// list are determined, their order is not. Sorting each list (in every image
// alike) compares the members. The grid has 128x128 cells; parameter 4 points
// to the lists, 128 indices each, and parameter 5 to their counts.
// Returns the lists that overflowed, whose members depend on the order too.
std::size_t sort_unordered_lists(const Capture &c, std::uint64_t lo, std::vector<std::uint8_t> &image)
{
    sort_particle_lists(c, lo, image);
    sort_block_numbers(c, lo, image);
    constexpr std::uint32_t kCells = 128 * 128, kSlots = 128;
    if (c.kernel.rfind("_Z19RasterizeConvexGrid", 0) != 0) return 0;
    // 96-byte structure, three float2, then the two pointers.
    if (c.params.size() != 144) throw std::runtime_error("unexpected RasterizeConvexGrid parameters");
    std::uint64_t lists, counts;
    std::memcpy(&lists, c.params.data() + 120, 8);
    std::memcpy(&counts, c.params.data() + 128, 8);
    lists = c.address(lists) - lo;
    counts = c.address(counts) - lo;
    if (lists + 4ull * kCells * kSlots > image.size() || counts + 4ull * kCells > image.size())
        throw std::runtime_error("RasterizeConvexGrid lists outside captured memory");
    std::size_t overflowed = 0;
    for (std::uint32_t cell = 0; cell < kCells; ++cell) {
        std::uint32_t count, entries[kSlots];
        std::memcpy(&count, image.data() + counts + 4ull * cell, 4);
        if (count > kSlots) ++overflowed;
        const std::uint32_t used = std::min(count, kSlots);
        std::uint8_t *list = image.data() + lists + 4ull * cell * kSlots;
        std::memcpy(entries, list, 4ull * used);
        std::sort(entries, entries + used);
        std::memcpy(list, entries, 4ull * used);
    }
    return overflowed;
}

// The worst of two half floats packed in a word: ULPs, and the difference.
// NaN and infinity only match themselves.
std::pair<int, double> half_difference(std::uint32_t a, std::uint32_t b)
{
    const auto value = [](std::uint32_t h) {
        const int exponent = static_cast<int>(h >> 10 & 31);
        const double m = exponent ? 1024 + (h & 1023) : h & 1023;
        return (h & 0x8000 ? -1 : 1) * std::ldexp(m, std::max(exponent, 1) - 25);
    };
    std::pair<int, double> worst{0, 0.0};
    for (int shift = 0; shift < 32; shift += 16) {
        const std::uint32_t x = a >> shift & 0xffff, y = b >> shift & 0xffff;
        if (x == y) continue;
        if ((x & 0x7c00) == 0x7c00 || (y & 0x7c00) == 0x7c00) return {1 << 30, HUGE_VAL};
        const auto ordered = [](std::uint32_t h) { return h & 0x8000 ? -static_cast<int>(h & 0x7fff) : static_cast<int>(h); };
        worst.first = std::max(worst.first, std::abs(ordered(x) - ordered(y)));
        worst.second = std::max(worst.second, std::fabs(value(x) - value(y)));
    }
    return worst;
}

struct ModuleCache {
    pxvk::ptx::Module module;
    std::map<std::string, pxvk::ptx::CompiledKernel> kernels;
    std::map<std::string, pxvk::vk::Shader *> shaders;
    std::map<std::string, pxvk::ptx::CompiledKernel> storage_kernels; // shared memory in a buffer
    std::map<std::string, pxvk::vk::Shader *> storage_shaders;
};

} // namespace

int main(int argc, char **argv)
{
    std::string device_selector;
    bool native_ftz = true;
    bool force_emulate_warps = false; // emulate warp-synchronous code even with 32-lane subgroups
    bool force_native_ftz = false; // timing experiments: skip FTZ emulation even if unsupported
    bool verbose = false;
    bool all_mismatches = false;
    bool native_rerun = false; // grade native's last repeat of the launch instead of pxvk's result
    bool no_contraction = false;
    bool force_storage_shared = false;
    int timing_runs = 0;
    fs::path dir, ptx_override, ptx_dir;
    std::string spirv_filter; // command run as "<filter> in.spv out.spv" on every kernel (experiments)
    std::vector<unsigned> wanted;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) device_selector = argv[++i];
        else if (arg == "--no-native-ftz") native_ftz = false;
        else if (arg == "--force-native-ftz") force_native_ftz = true;
        else if (arg == "--emulate-warps") force_emulate_warps = true;
        else if (arg == "--no-contract") no_contraction = true;
        else if (arg == "--storage-shared") force_storage_shared = true;
        else if (arg == "--verbose") verbose = true;
        else if (arg == "--mismatches") all_mismatches = true;
        else if (arg == "--native-rerun") native_rerun = true;
        else if (arg == "--time" && i + 1 < argc) timing_runs = std::atoi(argv[++i]);
        else if (arg == "--ptx" && i + 1 < argc) ptx_override = argv[++i];
        else if (arg == "--ptx-dir" && i + 1 < argc) ptx_dir = argv[++i];
        else if (arg == "--spirv-filter" && i + 1 < argc) spirv_filter = argv[++i];
        else if (dir.empty()) dir = arg;
        else wanted.push_back(static_cast<unsigned>(std::stoul(arg)));
    }
    if (dir.empty()) {
        std::fprintf(stderr, "usage: pxvk-replay [--device N] [--no-native-ftz] [--time N] [--verbose] [--mismatches] [--native-rerun] dir [ordinal...]\n");
        return 2;
    }
    // Missing native captures are an error, not "0/0 failed".
    const char *capture_hint = "Captures are recorded from native CUDA with tools/nvcuda-trace on an NVIDIA "
                               "machine and copied to other machines; see docs/testing.md.";
    if (!fs::is_directory(dir)) {
        std::fprintf(stderr, "capture folder not found: %s\n%s\n", dir.string().c_str(), capture_hint);
        return 2;
    }

    pxvk::vk::Device device;
    std::string error;
    if (!device.initialize(device_selector, error)) {
        std::fprintf(stderr, "vulkan: %s\n", error.c_str());
        return 2;
    }
    const auto &caps = device.caps();
    std::printf("device: %s (subgroup %u, native ftz %d, subgroup control %d, warp subgroup %u, float atomics %d, int64 %d, max heap %llu MiB)\n",
                caps.name.c_str(), caps.subgroup_size, caps.native_ftz, caps.subgroup_control, caps.warp_subgroup_size,
                caps.float_atomic_add, caps.int64, static_cast<unsigned long long>(caps.max_heap_bytes >> 20));
    pxvk::ptx::CompileOptions options;
    options.native_ftz = force_native_ftz || (native_ftz && caps.native_ftz);
    options.preserve_denorm = caps.preserve_denorm;
    options.preserve_nan = caps.preserve_nan;
    options.emulate_warps = force_emulate_warps || caps.narrow_subgroups();
    options.int64 = caps.int64;
    options.float_atomic_add = caps.float_atomic_add;
    options.shader_clock = caps.shader_clock;
    options.subgroup_shuffle = caps.subgroup_shuffle;
    options.subgroup_ballot = caps.subgroup_ballot;
    if (caps.maximal_reconvergence) options.warp_sync = pxvk::ptx::CompileOptions::WarpSync::maximal;
    options.heap_window_shift = caps.heap_window_shift;
    options.heap_windows = caps.heap_windows;
    options.no_contraction = no_contraction;
    device.set_timing(timing_runs > 0);

    std::vector<fs::path> metas;
    for (const auto &entry : fs::directory_iterator(dir))
        if (entry.path().extension() == ".txt" && entry.path().filename().string().rfind("capture_", 0) == 0)
            metas.push_back(entry.path());
    std::sort(metas.begin(), metas.end());
    if (metas.empty()) {
        std::fprintf(stderr, "no captures (capture_*.txt) in %s\n%s\n", dir.string().c_str(), capture_hint);
        return 2;
    }

    std::map<unsigned, std::unique_ptr<ModuleCache>> modules;
    // --ptx-dir: kernels of modules the tracer did not see (fatbin 0: older
    // tracers missed cuModuleLoadData(Ex), which APEX uses) are looked up by entry name
    // among the .ptx files of a folder extracted from the same runtime DLLs.
    std::vector<fs::path> ptx_files;
    std::map<std::string, unsigned> ptx_file_of; // entry name -> index into ptx_files
    if (!ptx_dir.empty()) {
        for (const auto &e : fs::recursive_directory_iterator(ptx_dir))
            if (e.is_regular_file() && e.path().extension() == ".ptx") ptx_files.push_back(e.path());
        std::sort(ptx_files.begin(), ptx_files.end());
        for (unsigned i = 0; i < ptx_files.size(); ++i) {
            std::ifstream in(ptx_files[i], std::ios::binary);
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            try {
                for (const auto &f : pxvk::ptx::parse(text).functions)
                    if (f.is_entry) ptx_file_of.emplace(f.name, i);
            } catch (const std::exception &) {
                // modules pxvk cannot parse cannot be replayed either
            }
        }
    }
    int failures = 0, total = 0;
    for (const fs::path &meta : metas) {
        // Any exception (corrupt capture, compile error, allocation failure)
        // fails this capture only, so the remaining ones are still graded.
        unsigned ordinal = 0;
        std::string short_name = meta.filename().string();
        bool counted = false;
        try {
        ordinal = static_cast<unsigned>(std::stoul(meta.stem().string().substr(8)));
        if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), ordinal) == wanted.end()) continue;
        Capture c = read_meta(meta);
        fs::path base = meta;
        base.replace_extension("");
        ++total;
        counted = true;
        short_name = c.kernel.substr(0, 48);
        auto fail = [&](const std::string &why) {
            std::printf("%06u %-48s FAIL %s\n", ordinal, short_name.c_str(), why.c_str());
            ++failures;
        };

        // Module and kernel compilation (cached per fatbin).
        const auto from_dir = c.fatbin == 0 ? ptx_file_of.find(c.kernel) : ptx_file_of.end();
        auto &cache = modules[from_dir != ptx_file_of.end() ? 1000000u + from_dir->second : c.fatbin];
        try {
            if (!cache && from_dir != ptx_file_of.end()) {
                cache = std::make_unique<ModuleCache>();
                std::ifstream in(ptx_files[from_dir->second], std::ios::binary);
                cache->module = pxvk::ptx::parse(
                    std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
            }
            if (!cache) {
                cache = std::make_unique<ModuleCache>();
                char name[32];
                std::snprintf(name, sizeof(name), "fatbin_%04u.ptx", c.fatbin);
                if (fs::exists(dir / name)) {
                    // PTX text loaded with cuModuleLoadData(Ex).
                    std::ifstream in(dir / name, std::ios::binary);
                    cache->module = pxvk::ptx::parse(
                        std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
                } else {
                    std::snprintf(name, sizeof(name), "fatbin_%04u.bin", c.fatbin);
                    std::ifstream in(dir / name, std::ios::binary);
                    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    const auto ptx = pxvk::fatbin::extract_ptx(bytes.data(), bytes.size());
                    if (ptx.empty()) throw std::runtime_error("fatbin has no PTX");
                    // The PTX the runtime would load: highest virtual architecture.
                    const auto best = std::max_element(ptx.begin(), ptx.end(), [](const auto &a, const auto &b) {
                        return a.sm_version < b.sm_version;
                    });
                    cache->module = pxvk::ptx::parse(best->text);
                }
                if (!ptx_override.empty()) {
                    // The override replaces only the module it was edited from:
                    // one that defines every entry of this fatbin.
                    std::ifstream override_in(ptx_override, std::ios::binary);
                    const std::string text((std::istreambuf_iterator<char>(override_in)), std::istreambuf_iterator<char>());
                    pxvk::ptx::Module edited = pxvk::ptx::parse(text);
                    bool covers = true;
                    for (const auto &f : cache->module.functions)
                        if (f.is_entry && !edited.find(f.name)) covers = false;
                    if (covers) cache->module = std::move(edited);
                }
            }
            if (!cache->kernels.count(c.kernel))
                cache->kernels[c.kernel] = pxvk::ptx::compile_kernel(cache->module, c.kernel, options);
        } catch (const std::exception &e) {
            fail(std::string("compile: ") + e.what());
            continue;
        }
        if (const auto *f = cache->module.find(c.kernel)) c.find_texture_objects(*f);
        // Launches whose shared memory exceeds the device limit use the
        // storage-backed variant.
        const bool storage = force_storage_shared ||
            cache->kernels[c.kernel].info.static_shared_bytes + c.shared > caps.max_shared_bytes;
        auto &kernels = storage ? cache->storage_kernels : cache->kernels;
        auto &shaders = storage ? cache->storage_shaders : cache->shaders;
        if (!kernels.count(c.kernel)) {
            pxvk::ptx::CompileOptions variant = options;
            variant.shared_in_storage = true;
            kernels[c.kernel] = pxvk::ptx::compile_kernel(cache->module, c.kernel, variant);
        }
        auto &kernel = kernels[c.kernel];
        if (!shaders.count(c.kernel) && !spirv_filter.empty()) {
            const fs::path in = fs::temp_directory_path() / "pxvk-filter-in.spv";
            const fs::path out = fs::temp_directory_path() / "pxvk-filter-out.spv";
            std::ofstream(in, std::ios::binary)
                .write(reinterpret_cast<const char *>(kernel.spirv.data()), kernel.spirv.size() * 4);
            fs::remove(out);
            const std::string command = spirv_filter + " \"" + in.string() + "\" -o \"" + out.string() + "\"";
            if (std::system(("\"" + command + "\"").c_str()) != 0 || !fs::exists(out)) { // cmd.exe strips outer quotes
                fail("spirv filter failed");
                continue;
            }
            std::ifstream file(out, std::ios::binary);
            std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            kernel.spirv.assign(bytes.size() / 4, 0);
            std::memcpy(kernel.spirv.data(), bytes.data(), bytes.size() / 4 * 4);
        }
        if (!shaders.count(c.kernel)) {
            shaders[c.kernel] = device.create_shader(kernel.spirv, kernel.info.launch_block_bytes,
                                                     kernel.info.warp_synchronous, storage, error);
            if (!shaders[c.kernel]) {
                fail(error);
                continue;
            }
        }
        pxvk::vk::Shader *shader = shaders[c.kernel];

        // Memory image.
        const std::vector<Region> before = read_sparse(base.string() + ".before", c);
        const std::vector<Region> after = read_sparse(base.string() + ".after", c);
        std::uint64_t lo = UINT64_MAX, hi = 0;
        auto extend = [&](std::uint64_t a, std::uint64_t size) {
            lo = std::min(lo, a);
            hi = std::max(hi, a + size);
        };
        for (const auto &a : c.allocations) extend(a.first, a.second);
        for (const auto &g : c.globals) extend(g.second.first, g.second.second);
        for (const auto &r : before) extend(r.address, r.bytes.size());
        for (const auto &r : after) extend(r.address, r.bytes.size());
        lo &= ~std::uint64_t(255);
        // Keep 64 KiB unused below the image, like the runtime's heap
        // reserve: the compiler's base+offset addressing relies on it.
        lo = lo >= 0x10000 ? lo - 0x10000 : 0;
        // 1 MiB probe area for the "pxvk_debug" symbol after the image.
        const std::uint64_t debug_address = (hi + 255) & ~std::uint64_t(255);
        hi = debug_address + (1u << 20);
        const std::uint64_t span = (hi - lo + 255) & ~std::uint64_t(255);
        device.set_heap_base(static_cast<std::uint32_t>(lo));
        if (!device.ensure_heap(span, error) || !device.fill(0, 0, static_cast<std::size_t>(device.heap_size()), error)) {
            fail(error);
            continue;
        }
        bool uploaded = true;
        for (const auto &r : before)
            if (!(uploaded = device.upload(r.address - lo, r.bytes.data(), r.bytes.size(), error))) break;
        if (!uploaded) {
            fail("upload: " + error);
            continue;
        }

        // Launch block: params then the texture table.
        std::vector<std::uint8_t> launch(kernel.info.launch_block_bytes, 0);
        std::memcpy(launch.data(), c.params.data(), std::min<std::size_t>(c.params.size(), kernel.info.param_bytes));
        if (c.params.size() != kernel.info.param_bytes) {
            fail("parameter size mismatch: captured " + std::to_string(c.params.size()) + ", PTX " +
                 std::to_string(kernel.info.param_bytes));
            continue;
        }
        for (std::size_t t = 0; t < kernel.info.textures.size(); ++t) {
            const auto found = c.textures.find(kernel.info.textures[t]);
            std::uint32_t entry[4] = {0, 0, 0, 0};
            if (const auto array = c.array_textures.find(kernel.info.textures[t]); array != c.array_textures.end()) {
                std::memcpy(entry, &array->second, 8);
            } else if (found != c.textures.end() && found->second.components > 0) {
                entry[0] = found->second.base;
                entry[1] = found->second.bytes / (4u * static_cast<std::uint32_t>(found->second.components));
                entry[2] = static_cast<std::uint32_t>(found->second.components);
            }
            std::memcpy(launch.data() + kernel.info.texture_table_offset + t * 16, entry, 16);
        }
        for (std::size_t i = 0; i < kernel.info.symbols.size(); ++i) {
            const auto &name = kernel.info.symbols[i];
            std::uint32_t address = 0;
            if (name == "pxvk_debug") {
                address = static_cast<std::uint32_t>(debug_address);
            } else {
                const auto found = c.globals.find(name);
                if (found == c.globals.end()) {
                    // Captures have the variables the program asked the driver
                    // about. Others belong to the module's kernels alone, as
                    // PhysX 3's blockSyncCounter, which starts and ends at 0.
                    if (i >= 128) throw std::runtime_error("too many uncaptured variables");
                    std::printf("    %s is not in the capture: replayed as zeros\n", name.c_str());
                    address = static_cast<std::uint32_t>(debug_address + (1u << 19) + 4096 * i);
                    std::memcpy(launch.data() + kernel.info.symbol_table_offset + 4 * i, &address, 4);
                    continue;
                }
                address = found->second.first;
            }
            std::memcpy(launch.data() + kernel.info.symbol_table_offset + 4 * i, &address, 4);
        }

        pxvk::vk::DispatchShape shape;
        std::copy(std::begin(c.grid), std::end(c.grid), shape.grid);
        std::copy(std::begin(c.block), std::end(c.block), shape.block);
        shape.shared_bytes = kernel.info.static_shared_bytes + c.shared;
        if (!device.dispatch(shader, shape, launch.data(), launch.size(), error)) {
            fail(error);
            continue;
        }
        std::vector<std::uint8_t> result(static_cast<std::size_t>(span));
        if (!device.download(result.data(), 0, result.size(), error)) {
            fail(error);
            continue;
        }

        // Expected image: zero + after records; and the before image for
        // counting what the kernel actually changed natively.
        std::vector<std::uint8_t> expected(static_cast<std::size_t>(span), 0), original(static_cast<std::size_t>(span), 0);
        for (const auto &r : after) std::memcpy(expected.data() + (r.address - lo), r.bytes.data(), r.bytes.size());
        for (const auto &r : before) std::memcpy(original.data() + (r.address - lo), r.bytes.data(), r.bytes.size());
        // Native's other results from the same memory, and where they differ.
        std::vector<std::vector<std::uint8_t>> reruns;
        for (int n = 2; fs::exists(base.string() + ".after" + std::to_string(n)); ++n) {
            reruns.push_back(expected); // the file has the pages that differ
            for (const auto &r : read_sparse(base.string() + ".after" + std::to_string(n), c))
                std::memcpy(reruns.back().data() + (r.address - lo), r.bytes.data(), r.bytes.size());
        }
        if (native_rerun) {
            if (reruns.empty()) {
                fail("the capture has no repeats (PXVK_CAPTURE_RERUNS)");
                continue;
            }
            result = reruns.back();
            reruns.pop_back();
        }
        const std::size_t overflowed = sort_unordered_lists(c, lo, expected);
        sort_unordered_lists(c, lo, result);
        sort_unordered_lists(c, lo, original);
        for (auto &image : reruns) sort_unordered_lists(c, lo, image);
        if (overflowed) std::printf("    %zu lists overflowed: their members depend on thread order\n", overflowed);
        std::size_t native_varies = 0, varying = 0;
        // Whether native's results differ here by at least as much as pxvk's
        // differs from the nearest of them.
        const auto within_native_spread = [&](std::size_t w, std::uint32_t e, std::uint32_t g) {
            float lowest, highest, value;
            std::memcpy(&value, &g, 4);
            std::memcpy(&lowest, &e, 4);
            highest = lowest;
            for (const auto &image : reruns) {
                float v;
                std::memcpy(&v, image.data() + w, 4);
                lowest = std::fmin(lowest, v);
                highest = std::fmax(highest, v);
            }
            const double spread = double(highest) - double(lowest);
            return spread > 0 && double(value) >= double(lowest) - spread && double(value) <= double(highest) + spread;
        };
        std::size_t changed = 0, exact_mismatch = 0, close = 0, near = 0, wrong = 0, wrong_int = 0, stray = 0;
        double max_rel = 0;
        int max_ulp = 0;
        std::vector<std::uint32_t> wrong_addresses;
        // --mismatches: every differing word with its grade.
        auto report = [&](std::size_t w, std::uint32_t e, std::uint32_t g, std::uint32_t o, const char *grade) {
            if (!all_mismatches) return;
            float fe, fg;
            std::memcpy(&fe, &e, 4);
            std::memcpy(&fg, &g, 4);
            std::printf("    %08x %-9s native=%08x (%g) vulkan=%08x (%g) before=%08x\n",
                        static_cast<unsigned>(lo + w), grade, e, fe, g, fg, o);
        };
        for (std::size_t w = 0; w + 4 <= debug_address - lo; w += 4) {
            std::uint32_t e, g, o;
            std::memcpy(&e, expected.data() + w, 4);
            std::memcpy(&g, result.data() + w, 4);
            std::memcpy(&o, original.data() + w, 4);
            if (e != o) ++changed;
            bool same_as_native = e == g, unstable = false;
            for (const auto &image : reruns) {
                std::uint32_t v;
                std::memcpy(&v, image.data() + w, 4);
                unstable |= v != e;
                same_as_native |= v == g;
            }
            if (unstable) ++native_varies;
            if (e == g) continue;
            ++exact_mismatch;
            if (same_as_native || (unstable && within_native_spread(w, e, g))) {
                ++varying;
                report(w, e, g, o, "varying");
                continue;
            }
            if (e == o) ++stray; // native left it untouched
            if (c.is_half(lo + w)) {
                const auto [half_ulp, difference] = half_difference(e, g);
                if (half_ulp <= 4) {
                    ++close;
                    max_ulp = std::max(max_ulp, half_ulp);
                    report(w, e, g, o, "ulp4-half");
                } else if (difference <= 1e-3) {
                    ++near;
                    report(w, e, g, o, "near-half");
                } else {
                    ++wrong;
                    if (wrong_addresses.size() < 6) wrong_addresses.push_back(static_cast<std::uint32_t>(lo + w));
                    report(w, e, g, o, "wrong-half");
                }
                continue;
            }
            // Memory images are untyped, and tolerances only make sense for
            // floats. Words with a zero exponent field are integers below
            // 2^23 (counts, indices, flags) or denormals, which PhysX's .ftz
            // arithmetic never produces: they must match exactly, or an
            // integer that is off by one would pass as "1 ULP". Signed zeros
            // are the exception.
            const auto exponent = [](std::uint32_t v) { return (v >> 23) & 0xffu; };
            const auto is_zero = [](std::uint32_t v) { return (v & 0x7fffffffu) == 0; };
            const bool zeros = is_zero(e) && is_zero(g);
            if (!zeros && ((exponent(e) == 0 && !is_zero(e)) || (exponent(g) == 0 && !is_zero(g)))) {
                ++wrong;
                ++wrong_int;
                if (wrong_addresses.size() < 6) wrong_addresses.push_back(static_cast<std::uint32_t>(lo + w));
                report(w, e, g, o, "wrong-int");
                continue;
            }
            const int ulp = ulp_distance(e, g);
            float fe, fg;
            std::memcpy(&fe, &e, 4);
            std::memcpy(&fg, &g, 4);
            // Scale by the pre-launch value as well: solver outputs are often
            // small deltas of large positions (catastrophic cancellation).
            float fo;
            std::memcpy(&fo, &o, 4);
            double scale = std::max(std::fabs(double(fe)), std::fabs(double(fg)));
            if (std::isfinite(fo)) scale = std::max(scale, std::fabs(double(fo)));
            const double rel = scale > 0 ? std::fabs(double(fe) - double(fg)) / scale : 0.0;
            if (ulp <= 4) {
                ++close;
                max_ulp = std::max(max_ulp, ulp);
                report(w, e, g, o, "ulp4");
            } else if (std::isfinite(fe) && std::isfinite(fg) &&
                       (rel <= 1e-3 ||
                        // Absolute closeness for float-sized values, and for
                        // a tiny float against exact zero (solver values
                        // converging to 0). Not between two tiny nonzero
                        // values: 32-bit pointers read as such floats, and
                        // any difference between them is below 1e-4.
                        (std::fabs(double(fe) - double(fg)) <= 1e-4 &&
                         ((exponent(e) >= 0x60u && exponent(g) >= 0x60u) || is_zero(e) || is_zero(g))))) {
                ++near;
                max_rel = std::max(max_rel, rel);
                report(w, e, g, o, "near");
            } else {
                ++wrong;
                if (wrong_addresses.size() < 6) wrong_addresses.push_back(static_cast<std::uint32_t>(lo + w));
                report(w, e, g, o, "wrong");
            }
        }
        for (std::uint64_t a = debug_address; a < debug_address + (1u << 19); a += 4) {
            std::uint32_t v;
            std::memcpy(&v, result.data() + (a - lo), 4);
            if (v != 0) {
                float f;
                std::memcpy(&f, &v, 4);
                std::printf("    debug[%u] = %08x (%u, %g)\n", static_cast<unsigned>((a - debug_address) / 4), v, v, f);
            }
        }
        std::string timing;
        if (timing_runs > 0) {
            double best = 1e30;
            for (int run = 0; run < timing_runs; ++run) {
                for (const auto &r : before) device.upload(r.address - lo, r.bytes.data(), r.bytes.size(), error);
                device.dispatch(shader, shape, launch.data(), launch.size(), error);
                device.synchronize(error);
                for (double t : device.last_dispatch_times()) best = std::min(best, t);
            }
            char text[64];
            if (c.native_gpu_ms >= 0)
                std::snprintf(text, sizeof(text), " gpu=%.4fms native=%.4fms", best, c.native_gpu_ms);
            else
                std::snprintf(text, sizeof(text), " gpu=%.4fms", best);
            timing = text;
        }
        std::string varies;
        if (!reruns.empty())
            varies = " native_varies=" + std::to_string(native_varies) + " varying=" + std::to_string(varying);
        const bool ok = wrong == 0;
        if (!ok) ++failures;
        std::printf("%06u %-48s %s f=%u changed=%zu mismatched=%zu ulp4=%zu(max %d) near=%zu(rel %.1e) wrong=%zu wrong_int=%zu stray=%zu%s\n",
                    ordinal, short_name.c_str(), !ok ? "BAD  " : exact_mismatch == 0 ? "EXACT" : "ok   ",
                    c.frame, changed, exact_mismatch, close, max_ulp, near, max_rel, wrong, wrong_int, stray,
                    (varies + timing).c_str());
        if (!ok && verbose) {
            for (std::uint32_t a : wrong_addresses) {
                std::uint32_t e, g, o;
                std::memcpy(&e, expected.data() + (a - lo), 4);
                std::memcpy(&g, result.data() + (a - lo), 4);
                std::memcpy(&o, original.data() + (a - lo), 4);
                float fe, fg;
                std::memcpy(&fe, &e, 4);
                std::memcpy(&fg, &g, 4);
                std::printf("    %08x native=%08x (%g) vulkan=%08x (%g) before=%08x\n", a, e, fe, g, fg, o);
            }
        }
        std::fflush(stdout);
        } catch (const std::exception &e) {
            if (!counted) ++total;
            ++failures;
            std::printf("%06u %-48s FAIL %s\n", ordinal, short_name.c_str(), e.what());
            std::fflush(stdout);
        }
    }
    if (total == 0) {
        std::fprintf(stderr, "none of the requested capture ordinals exist in %s\n", dir.string().c_str());
        return 2;
    }
    std::printf("%d/%d captures failed\n", failures, total);
    return failures == 0 ? 0 : 1;
}

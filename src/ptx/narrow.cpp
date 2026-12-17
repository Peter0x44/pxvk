#include "narrow.h"

#include <map>
#include <set>

namespace pxvk::ptx {

namespace {

using Kind = Operand::Kind;

bool is_int64(const Type &t) { return t.bits == 64 && (t.kind == 'b' || t.kind == 'u' || t.kind == 's'); }

Operand reg_operand(const std::string &name)
{
    Operand o;
    o.kind = Kind::reg;
    o.name = name;
    return o;
}

Operand imm_operand(std::uint32_t value)
{
    Operand o;
    o.kind = Kind::imm;
    o.imm = value;
    return o;
}

Operand sink_operand()
{
    Operand o;
    o.kind = Kind::symbol;
    o.name = "_";
    return o;
}

Operand vector_operand(std::vector<Operand> elems)
{
    Operand o;
    o.kind = Kind::vector;
    o.elems = std::move(elems);
    return o;
}

bool is_sink(const Operand &o) { return o.kind == Kind::symbol && o.name == "_"; }

// The last type modifier: the operation's, or a conversion's source. `found`
// is false for instructions without one.
struct LastType {
    bool found = false;
    Type type;
    std::size_t index = 0;
};

LastType last_type(const Instruction &in)
{
    for (std::size_t i = in.mods.size(); i-- > 0;) {
        LastType t;
        if (parse_type_name(in.mods[i], t.type)) {
            t.found = true;
            t.index = i;
            return t;
        }
    }
    return {};
}

// A conversion's destination type modifier, before its source's.
LastType cvt_destination(const Instruction &in)
{
    const LastType source = last_type(in);
    for (std::size_t i = source.index; source.found && i-- > 0;) {
        LastType t;
        if (parse_type_name(in.mods[i], t.type)) {
            t.found = true;
            t.index = i;
            return t;
        }
    }
    return {};
}

std::string name32(const Type &t) { return std::string(1, t.kind) + "32"; }

bool writes_first_operand(const Instruction &in)
{
    static const std::set<std::string> none = {"st", "red", "bra", "bar", "membar", "ret",
                                               "exit", "call", "trap", "brkpt", "sust", "pmevent"};
    return !in.operands.empty() && none.count(in.op) == 0;
}

// 64-bit operations whose low 32 result bits depend only on the low 32 bits
// of their 64-bit sources.
bool low_bits_suffice(const Instruction &in)
{
    static const std::set<std::string> ops = {"add", "sub", "neg", "not", "and", "or",
                                              "xor", "mov", "selp", "shl", "cvta"};
    if (in.has("cc") || in.has("sat")) return false;
    if (ops.count(in.op)) return true;
    return (in.op == "mul" || in.op == "mad") && !in.has("hi"); // .lo, and .wide from 32-bit operands
}

class Narrower {
public:
    Narrower(const Function &function, bool native_int64) : f_(function), native_(native_int64) {}

    Function run()
    {
        collect_registers();
        if (wide_.empty() && !has_wide_operation()) return f_;
        find_full_registers();

        Function out = f_;
        out.body.clear();
        out_ = &out;
        for (const Statement &s : f_.body) {
            if (s.is_label) {
                out.body.push_back(s);
                continue;
            }
            rewrite(s.inst);
        }
        declare_registers(out);
        return out;
    }

private:
    const Function &f_;
    const bool native_;
    Function *out_ = nullptr;
    std::set<std::string> wide_; // registers declared 64-bit integer
    std::set<std::string> full_; // those whose upper half can matter
    std::vector<RegDecl> temporaries_;
    const Instruction *current_ = nullptr;

    // ---- analysis ------------------------------------------------------------
    void collect_registers()
    {
        for (const RegDecl &decl : f_.regs) {
            if (!is_int64(decl.type)) continue;
            if (decl.count == 0) wide_.insert(decl.name);
            for (std::uint32_t i = 0; i < decl.count; ++i) wide_.insert(decl.name + std::to_string(i));
        }
    }

    // A 64-bit operation need not involve a 64-bit register (st.u64 [x], 0).
    bool has_wide_operation() const
    {
        for (const Statement &s : f_.body) {
            if (s.is_label) continue;
            const LastType t = last_type(s.inst);
            if (t.found && is_int64(t.type)) return true;
        }
        return false;
    }

    bool is_wide(const Operand &o) const { return o.kind == Kind::reg && wide_.count(o.name) != 0; }
    bool is_full(const Operand &o) const { return o.kind == Kind::reg && full_.count(o.name) != 0; }

    // Whether some destination of the instruction keeps its upper half.
    bool full_destination(const Instruction &in) const
    {
        if (!writes_first_operand(in)) return false;
        if (is_full(in.operands[0])) return true;
        for (const Operand &e : in.operands[0].elems)
            if (is_full(e)) return true;
        return false;
    }

    bool demand(const Operand &o)
    {
        bool changed = false;
        if (is_wide(o)) changed = full_.insert(o.name).second;
        if (o.kind == Kind::vector)
            for (const Operand &e : o.elems) changed |= demand(e);
        return changed;
    }

    // Backwards from the uses: a register is "full" if its upper half reaches
    // anything but an address, a truncation or another register's upper half
    // that does not matter either.
    void find_full_registers()
    {
        for (bool changed = true; changed;) {
            changed = false;
            for (const Statement &s : f_.body) {
                if (s.is_label) continue;
                const Instruction &in = s.inst;
                const LastType type = last_type(in);
                if (!type.found) continue;
                const bool first_is_destination = writes_first_operand(in);
                if (in.op == "ld") continue; // only an address
                if (in.op == "tex") { // a texture object uses both halves
                    changed |= demand(in.operands[1].elems[0]);
                    continue;
                }
                if (in.op == "suld" || in.op == "sust") { // so does a surface object
                    const bool store = in.op == "sust";
                    changed |= demand(in.operands[store ? 0 : 1].elems[0]);
                    if (store && is_int64(type.type)) changed |= demand(in.operands[1]);
                    continue;
                }
                if (in.op == "cvt") {
                    const LastType to = cvt_destination(in);
                    if (is_int64(type.type) &&
                        (to.type.is_float() || in.has("sat") || (is_int64(to.type) && full_destination(in))))
                        changed |= demand(in.operands[1]);
                    continue;
                }
                if (in.op == "mov" && in.operands[0].kind == Kind::vector) {
                    if (in.operands[0].elems.size() == 2 && !is_sink(in.operands[0].elems[1]))
                        changed |= demand(in.operands[1]);
                    continue;
                }
                if (in.op == "mad" && in.has("wide")) {
                    if (full_destination(in)) changed |= demand(in.operands[3]);
                    continue;
                }
                if (!is_int64(type.type)) continue; // reads the low half
                if (low_bits_suffice(in) && !full_destination(in)) continue;
                for (std::size_t i = first_is_destination ? 1 : 0; i < in.operands.size(); ++i) {
                    if (in.operands[i].kind == Kind::address) continue;
                    if ((in.op == "shl" || in.op == "shr") && i == 2) continue; // a 32-bit amount
                    changed |= demand(in.operands[i]);
                }
            }
        }
    }

    // ---- output ----------------------------------------------------------------
    static std::string low_name(const std::string &name) { return name + "$lo"; }
    static std::string high_name(const std::string &name) { return name + "$hi"; }

    void declare_registers(Function &out) const
    {
        out.regs.clear();
        for (const RegDecl &decl : f_.regs)
            if (!is_int64(decl.type)) out.regs.push_back(decl);
        auto add = [&](const std::string &name, Type type) {
            RegDecl r;
            r.type = type;
            r.name = name;
            out.regs.push_back(r);
        };
        for (const std::string &name : wide_) {
            if (full_.count(name) == 0) {
                add(name, Type{'u', 32});
            } else if (native_) {
                add(name, Type{'u', 64});
            } else {
                add(low_name(name), Type{'u', 32});
                add(high_name(name), Type{'u', 32});
            }
        }
        out.regs.insert(out.regs.end(), temporaries_.begin(), temporaries_.end());
    }

    Operand temporary(Type type = Type{'u', 32})
    {
        RegDecl r;
        r.type = type;
        r.name = "%int64$" + std::to_string(temporaries_.size());
        temporaries_.push_back(r);
        return reg_operand(r.name);
    }

    Operand predicate() { return temporary(Type{'p', 1}); }

    void push(Instruction in)
    {
        Statement s;
        s.inst = std::move(in);
        out_->body.push_back(std::move(s));
    }

    // A new instruction under the current one's guard.
    void emit(const std::string &op, std::vector<std::string> mods, std::vector<Operand> operands)
    {
        Instruction in;
        in.op = op;
        in.mods = std::move(mods);
        in.guard = current_->guard;
        in.guard_negated = current_->guard_negated;
        in.operands = std::move(operands);
        in.line = current_->line;
        push(std::move(in));
    }

    Operand compute(const std::string &op, std::vector<std::string> mods, std::vector<Operand> sources)
    {
        const Operand d = temporary();
        sources.insert(sources.begin(), d);
        emit(op, std::move(mods), std::move(sources));
        return d;
    }

    [[noreturn]] void unsupported() const
    {
        throw Error(current_->text() + " needs 64-bit integers, which the device does not support", current_->line);
    }

    // ---- rewriting ---------------------------------------------------------------
    void rewrite(const Instruction &source)
    {
        current_ = &source;
        Instruction in = source;
        const LastType type = last_type(in);
        if (!type.found) return push(std::move(in));

        if (in.op == "cvt") {
            // Reading only the low half of a 64-bit source.
            const LastType to = cvt_destination(in);
            if (is_int64(type.type) && !to.type.is_float() && !in.has("sat") && !full_destination(in))
                in.mods[type.index] = name32(type.type);
            if (is_int64(to.type) && !full_destination(in) && !type.type.is_float()) {
                // cvt.u64.u32 becomes cvt.u32.u32, cvt.s64.s16 cvt.s32.s16.
                in.mods[to.index] = name32(to.type);
            }
        } else if ((in.op == "ld" || in.op == "suld") && is_int64(type.type) && !full_destination(in)) {
            return load_low_halves(in, type);
        } else if (in.op == "mov" && in.operands[0].kind == Kind::vector) {
            if (in.operands[0].elems.size() == 2 && is_sink(in.operands[0].elems[1])) {
                in.operands[0] = Operand(in.operands[0].elems[0]);
                in.mods[type.index] = "b32";
            }
        } else if (low_bits_suffice(in) && !full_destination(in)) {
            if (in.has("wide") && type.type.bits == 32) {
                for (std::string &m : in.mods)
                    if (m == "wide") m = "lo";
            } else if (is_int64(type.type)) {
                in.mods[type.index] = name32(type.type);
                if (in.op == "mov" && in.operands[1].kind == Kind::vector) // mov.b64 d, {lo, hi}
                    in.operands[1] = Operand(in.operands[1].elems[0]);
            }
        }
        if (native_) return push(std::move(in));
        split(std::move(in));
    }

    // ld.u64 into registers whose upper halves do not matter.
    void load_low_halves(Instruction in, const LastType &type)
    {
        if (in.operands[0].kind != Kind::vector) {
            in.mods[type.index] = name32(type.type);
            return push(std::move(in));
        }
        std::vector<Operand> words;
        for (const Operand &e : in.operands[0].elems) {
            words.push_back(e);
            words.push_back(sink_operand());
        }
        load_store_words(in, type, std::move(words), 0);
    }

    // The instruction (ld or st) with its 64-bit values as 32-bit words.
    void load_store_words(Instruction in, const LastType &type, std::vector<Operand> words, std::size_t index)
    {
        if (words.size() != 2 && words.size() != 4) throw Error("unsupported " + in.text(), in.line);
        std::vector<std::string> mods;
        for (std::size_t i = 0; i < in.mods.size(); ++i) {
            if (in.mods[i] == "v2" || in.mods[i] == "v4") continue;
            if (i == type.index) mods.push_back(words.size() == 2 ? "v2" : "v4");
            mods.push_back(i == type.index ? std::string("b32") : in.mods[i]);
        }
        in.mods = std::move(mods);
        in.operands[index] = vector_operand(std::move(words));
        push(std::move(in));
    }

    // ---- pairs of 32-bit registers (no native_int64) --------------------------------
    struct Pair {
        Operand lo, hi;
    };

    Pair halves(const Operand &o) const
    {
        if (is_full(o)) return {reg_operand(low_name(o.name)), reg_operand(high_name(o.name))};
        if (o.kind == Kind::imm) {
            const std::uint64_t value = static_cast<std::uint64_t>(o.imm);
            return {imm_operand(static_cast<std::uint32_t>(value)), imm_operand(static_cast<std::uint32_t>(value >> 32))};
        }
        if (o.kind == Kind::fimm || o.kind == Kind::vector) unsupported();
        return {o, imm_operand(0)}; // symbols, special registers and 32-bit registers
    }

    // Full registers read as 32-bit values.
    void use_low_halves(Operand &o) const
    {
        if (o.kind == Kind::reg || (o.kind == Kind::address && o.base == Operand::Base::reg))
            if (full_.count(o.name)) o.name = low_name(o.name);
        for (Operand &e : o.elems) use_low_halves(e);
    }

    void assign(const Operand &destination, const Pair &value)
    {
        if (is_full(destination)) {
            emit("mov", {"b32"}, {reg_operand(low_name(destination.name)), value.lo});
            emit("mov", {"b32"}, {reg_operand(high_name(destination.name)), value.hi});
        } else if (!is_sink(destination)) {
            emit("mov", {"b32"}, {destination, value.lo});
        }
    }

    // The upper half of a 32-bit value widened to 64 bits. `copy` is a
    // temporary holding the value.
    Operand extension(const Operand &copy, bool is_signed)
    {
        if (!is_signed) return imm_operand(0);
        return compute("shr", {"s32"}, {copy, imm_operand(31)});
    }

    Pair add(const Pair &a, const Pair &b)
    {
        Pair r;
        r.lo = compute("add", {"u32"}, {a.lo, b.lo});
        const Operand carry = predicate();
        emit("setp", {"lt", "u32"}, {carry, r.lo, a.lo});
        const Operand high = compute("add", {"u32"}, {a.hi, b.hi});
        const Operand carried = compute("add", {"u32"}, {high, imm_operand(1)});
        r.hi = compute("selp", {"b32"}, {carried, high, carry});
        return r;
    }

    Pair subtract(const Pair &a, const Pair &b)
    {
        Pair r;
        const Operand borrow = predicate();
        emit("setp", {"lt", "u32"}, {borrow, a.lo, b.lo});
        r.lo = compute("sub", {"u32"}, {a.lo, b.lo});
        const Operand high = compute("sub", {"u32"}, {a.hi, b.hi});
        const Operand borrowed = compute("sub", {"u32"}, {high, imm_operand(1)});
        r.hi = compute("selp", {"b32"}, {borrowed, high, borrow});
        return r;
    }

    Pair multiply(const Pair &a, const Pair &b)
    {
        Pair r;
        r.lo = compute("mul", {"lo", "u32"}, {a.lo, b.lo});
        const Operand high = compute("mul", {"hi", "u32"}, {a.lo, b.lo});
        const Operand left = compute("mad", {"lo", "u32"}, {a.lo, b.hi, high});
        r.hi = compute("mad", {"lo", "u32"}, {a.hi, b.lo, left});
        return r;
    }

    // PTX clamps 32-bit shift amounts, so an out-of-range amount (including a
    // negative one, read as a large unsigned value) contributes zero.
    Pair shift(const Instruction &in, bool is_signed)
    {
        const Pair a = halves(in.operands[1]);
        Operand amount = in.operands[2];
        use_low_halves(amount);
        const Operand n = compute("mov", {"u32"}, {amount});
        const Operand rest = compute("sub", {"u32"}, {imm_operand(32), n});   // 32 - n
        const Operand beyond = compute("sub", {"u32"}, {n, imm_operand(32)}); // n - 32
        Pair r;
        if (in.op == "shl") {
            r.lo = compute("shl", {"b32"}, {a.lo, n});
            const Operand own = compute("shl", {"b32"}, {a.hi, n});
            const Operand crossing = compute("shr", {"u32"}, {a.lo, rest});
            const Operand whole = compute("shl", {"b32"}, {a.lo, beyond});
            r.hi = compute("or", {"b32"}, {compute("or", {"b32"}, {own, crossing}), whole});
            return r;
        }
        const Operand own = compute("shr", {"u32"}, {a.lo, n});
        const Operand crossing = compute("shl", {"b32"}, {a.hi, rest});
        const Operand below = compute("or", {"b32"}, {own, crossing});
        const Operand whole = compute("shr", {is_signed ? "s32" : "u32"}, {a.hi, beyond});
        const Operand within = predicate();
        emit("setp", {"lt", "u32"}, {within, n, imm_operand(32)});
        r.lo = compute("selp", {"b32"}, {below, whole, within});
        r.hi = compute("shr", {is_signed ? "s32" : "u32"}, {a.hi, n});
        return r;
    }

    void compare(const Instruction &in, const Type &type)
    {
        if (!in.pred_dest.empty()) unsupported();
        std::string cmp, combine;
        for (const std::string &m : in.mods) {
            Type ignored;
            if (parse_type_name(m, ignored)) continue;
            if (m == "and" || m == "or" || m == "xor") combine = m;
            else cmp = m;
        }
        const Pair a = halves(in.operands[1]), b = halves(in.operands[2]);
        const Operand low = predicate(), result = predicate();
        if (cmp == "eq" || cmp == "ne") {
            emit("setp", {cmp, "b32"}, {low, a.lo, b.lo});
            emit("setp", {cmp, cmp == "eq" ? "and" : "or", "b32"}, {result, a.hi, b.hi, low});
        } else {
            // The unsigned names (lo, ls, hi, hs) ignore the type's sign.
            static const std::map<std::string, std::string> unsigned_names = {
                {"lo", "lt"}, {"ls", "le"}, {"hi", "gt"}, {"hs", "ge"}};
            bool is_signed = type.kind == 's';
            if (const auto found = unsigned_names.find(cmp); found != unsigned_names.end()) {
                cmp = found->second;
                is_signed = false;
            }
            if (cmp != "lt" && cmp != "le" && cmp != "gt" && cmp != "ge") unsupported();
            const std::string strict = cmp == "lt" || cmp == "le" ? "lt" : "gt";
            const Operand tie = predicate();
            emit("setp", {cmp, "u32"}, {low, a.lo, b.lo});
            emit("setp", {"eq", "and", "b32"}, {tie, a.hi, b.hi, low});
            emit("setp", {strict, "or", is_signed ? "s32" : "u32"}, {result, a.hi, b.hi, tie});
        }
        if (combine.empty()) emit("mov", {"pred"}, {in.operands[0], result});
        else emit(combine, {"pred"}, {in.operands[0], result, in.operands[3]});
    }

    void split(Instruction in)
    {
        const LastType type = last_type(in);
        const bool int64 = is_int64(type.type);
        const std::string &op = in.op;

        if (op == "ld" && int64) {
            std::vector<Operand> words;
            auto add_words = [&](const Operand &o) {
                if (is_full(o)) {
                    words.push_back(reg_operand(low_name(o.name)));
                    words.push_back(reg_operand(high_name(o.name)));
                } else {
                    words.push_back(o);
                    words.push_back(sink_operand());
                }
            };
            if (in.operands[0].kind == Kind::vector)
                for (const Operand &e : in.operands[0].elems) add_words(e);
            else
                add_words(in.operands[0]);
            use_low_halves(in.operands[1]);
            return load_store_words(std::move(in), type, std::move(words), 0);
        }
        if (op == "tex") {
            Operand &handle = in.operands[1].elems[0];
            if (is_full(handle)) handle = vector_operand({reg_operand(low_name(handle.name)), reg_operand(high_name(handle.name))});
        }
        if (op == "suld" || op == "sust") {
            const std::size_t surface = op == "sust" ? 0 : 1, data = 1 - surface;
            Operand &handle = in.operands[surface].elems[0];
            if (is_full(handle)) handle = vector_operand({reg_operand(low_name(handle.name)), reg_operand(high_name(handle.name))});
            if (!int64) return push(std::move(in));
            std::vector<Operand> words;
            for (const Operand &e : in.operands[data].kind == Kind::vector ? in.operands[data].elems
                                                                           : std::vector<Operand>{in.operands[data]}) {
                if (op == "suld" && !is_full(e)) {
                    words.push_back(e);
                    words.push_back(sink_operand());
                } else {
                    const Pair value = halves(e);
                    words.push_back(value.lo);
                    words.push_back(value.hi);
                }
            }
            return load_store_words(std::move(in), type, std::move(words), data);
        }
        if (op == "st" && int64) {
            std::vector<Operand> words;
            auto add_words = [&](const Operand &o) {
                const Pair value = halves(o);
                words.push_back(value.lo);
                words.push_back(value.hi);
            };
            if (in.operands[1].kind == Kind::vector)
                for (const Operand &e : in.operands[1].elems) add_words(e);
            else
                add_words(in.operands[1]);
            use_low_halves(in.operands[0]);
            return load_store_words(std::move(in), type, std::move(words), 1);
        }
        if (op == "cvt") {
            const LastType to = cvt_destination(in);
            if (in.has("sat") && (int64 || is_int64(to.type))) unsupported();
            if (is_int64(to.type)) {
                if (type.type.is_float()) unsupported();
                if (int64) return assign(in.operands[0], halves(in.operands[1]));
                // Sign- or zero-extended as the source type says.
                Operand from = in.operands[1];
                use_low_halves(from);
                const bool is_signed = type.type.is_signed();
                const Operand low = compute("cvt", {is_signed ? "s32" : "u32", in.mods[type.index]}, {from});
                return assign(in.operands[0], {low, extension(low, is_signed)});
            }
            if (int64) unsupported(); // to float: integer destinations read the low half already
        }
        if (op == "setp" && int64) return compare(in, type.type);
        if (op == "mov" && in.operands[0].kind == Kind::vector && int64) {
            const Pair value = halves(in.operands[1]);
            // {lo, hi} are 32-bit registers, never halves of the source.
            emit("mov", {"b32"}, {in.operands[0].elems[0], value.lo});
            emit("mov", {"b32"}, {in.operands[0].elems[1], value.hi});
            return;
        }
        if ((op == "mul" || op == "mad") && in.has("wide") && type.type.bits == 32) {
            Operand a = in.operands[1], b = in.operands[2];
            use_low_halves(a);
            use_low_halves(b);
            const std::string t = name32(type.type);
            Pair product{compute("mul", {"lo", t}, {a, b}), compute("mul", {"hi", t}, {a, b})};
            if (op == "mad") product = add(product, halves(in.operands[3]));
            return assign(in.operands[0], product);
        }
        if (int64) {
            if (op == "mov" && in.operands[1].kind == Kind::vector) {
                if (in.operands[1].elems.size() != 2) unsupported();
                return assign(in.operands[0], {in.operands[1].elems[0], in.operands[1].elems[1]});
            }
            if (op == "mov" || op == "cvta") return assign(in.operands[0], halves(in.operands[1]));
            if (op == "add" || op == "sub") {
                if (in.has("cc") || in.has("sat")) unsupported();
                const Pair a = halves(in.operands[1]), b = halves(in.operands[2]);
                return assign(in.operands[0], op == "add" ? add(a, b) : subtract(a, b));
            }
            if (op == "neg") return assign(in.operands[0], subtract({imm_operand(0), imm_operand(0)}, halves(in.operands[1])));
            if ((op == "mul" || op == "mad") && in.has("lo")) {
                Pair product = multiply(halves(in.operands[1]), halves(in.operands[2]));
                if (op == "mad") product = add(product, halves(in.operands[3]));
                return assign(in.operands[0], product);
            }
            if (op == "and" || op == "or" || op == "xor") {
                const Pair a = halves(in.operands[1]), b = halves(in.operands[2]);
                return assign(in.operands[0], {compute(op, {"b32"}, {a.lo, b.lo}), compute(op, {"b32"}, {a.hi, b.hi})});
            }
            if (op == "not") {
                const Pair a = halves(in.operands[1]);
                return assign(in.operands[0], {compute(op, {"b32"}, {a.lo}), compute(op, {"b32"}, {a.hi})});
            }
            if (op == "selp") {
                const Pair a = halves(in.operands[1]), b = halves(in.operands[2]);
                const Operand &p = in.operands[3];
                return assign(in.operands[0], {compute(op, {"b32"}, {a.lo, b.lo, p}), compute(op, {"b32"}, {a.hi, b.hi, p})});
            }
            if (op == "shl" || op == "shr") return assign(in.operands[0], shift(in, type.type.is_signed()));
            if (op == "clz") {
                const Pair a = halves(in.operands[1]);
                const Operand high = compute(op, {"b32"}, {a.hi}), low = compute(op, {"b32"}, {a.lo});
                const Operand both = compute("add", {"u32"}, {low, imm_operand(32)});
                const Operand empty = predicate();
                emit("setp", {"eq", "u32"}, {empty, a.hi, imm_operand(0)});
                emit("selp", {"b32"}, {in.operands[0], both, high, empty});
                return;
            }
            if (op == "popc") {
                const Pair a = halves(in.operands[1]);
                emit("add", {"u32"}, {in.operands[0], compute(op, {"b32"}, {a.lo}), compute(op, {"b32"}, {a.hi})});
                return;
            }
            unsupported();
        }

        // A 32-bit operation: 64-bit sources give their low halves, and a
        // 64-bit destination is extended as the type says.
        const bool has_destination = writes_first_operand(in);
        std::vector<Operand> extended;
        for (std::size_t i = 0; i < in.operands.size(); ++i) {
            if (i == 0 && has_destination) {
                if (is_full(in.operands[0])) extended.push_back(in.operands[0]);
                for (const Operand &e : in.operands[0].elems)
                    if (is_full(e)) extended.push_back(e);
            }
            use_low_halves(in.operands[i]);
        }
        const bool is_signed = type.type.is_signed();
        push(std::move(in));
        for (const Operand &o : extended) {
            const Operand high = reg_operand(high_name(o.name));
            if (is_signed) emit("shr", {"s32"}, {high, reg_operand(low_name(o.name)), imm_operand(31)});
            else emit("mov", {"b32"}, {high, imm_operand(0)});
        }
    }
};

} // namespace

Function narrow_int64(const Function &function, bool native_int64)
{
    return Narrower(function, native_int64).run();
}

} // namespace pxvk::ptx

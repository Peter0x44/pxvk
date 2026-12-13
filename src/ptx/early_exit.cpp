#include "early_exit.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>

namespace pxvk::ptx {

namespace {

using Kind = Operand::Kind;

const char *const kLive = "%pxvk_live";
const char *const kGuard = "%pxvk_guard";
const char *const kExitLabel = "$pxvk_exit";

Operand pred_operand(const std::string &name)
{
    Operand o;
    o.kind = Kind::reg;
    o.name = name;
    return o;
}

Instruction make(const char *op, std::vector<std::string> mods, std::vector<Operand> operands, int line)
{
    Instruction in;
    in.op = op;
    in.mods = std::move(mods);
    in.operands = std::move(operands);
    in.line = line;
    return in;
}

bool is_return(const Instruction &in) { return in.op == "ret" || in.op == "exit"; }

struct Block {
    std::size_t begin = 0, end = 0; // statements; the terminator, if any, is end - 1
    std::vector<int> next;          // without an early exit's edge to the return
    bool has_bar = false;
};

class Keeper {
public:
    explicit Keeper(Function &function) : f_(function) {}

    EarlyExit run()
    {
        bool any_bar = false;
        for (const Statement &s : f_.body) any_bar |= !s.is_label && s.inst.op == "bar";
        if (!any_bar) return EarlyExit::none;
        build_blocks();
        find_exits();
        // An exit all threads take together skips the barriers with everyone.
        for (;;) {
            find_uniform_registers();
            const auto uniform = std::find_if(exits_.begin(), exits_.end(), [&](const auto &e) {
                return !divergent_[e.first] && uniform_guard(terminator(e.first));
            });
            if (uniform == exits_.end()) break;
            if (uniform->second != -1) {
                auto &next = blocks_[uniform->first].next;
                next.insert(exit_is_taken_[uniform->first] ? next.begin() : next.end(), uniform->second);
            }
            exits_.erase(uniform);
        }
        if (exits_.empty()) return other_exit() ? EarlyExit::unhandled : EarlyExit::none;
        if (!supported()) return EarlyExit::unhandled;
        rewrite();
        return EarlyExit::kept;
    }

private:
    const Instruction *terminator(std::size_t b) const
    {
        const Block &block = blocks_[b];
        if (block.end == block.begin || f_.body[block.end - 1].is_label) return nullptr;
        const Instruction &in = f_.body[block.end - 1].inst;
        return in.op == "bra" || is_return(in) ? &in : nullptr;
    }

    void build_blocks()
    {
        std::map<std::string, int> labels;
        std::size_t begin = 0;
        const auto close = [&](std::size_t end) {
            if (end == begin) return;
            Block b;
            b.begin = begin;
            b.end = end;
            blocks_.push_back(b);
            begin = end;
        };
        for (std::size_t i = 0; i < f_.body.size(); ++i) {
            const Statement &s = f_.body[i];
            if (s.is_label) {
                // Consecutive labels share a block.
                if (i != begin && !f_.body[i - 1].is_label) close(i);
                labels[s.label] = static_cast<int>(blocks_.size());
            } else if (s.inst.op == "bra" || is_return(s.inst)) {
                close(i + 1);
            }
        }
        close(f_.body.size());
        const int count = static_cast<int>(blocks_.size());
        for (int b = 0; b < count; ++b) {
            Block &block = blocks_[static_cast<std::size_t>(b)];
            for (std::size_t i = block.begin; i < block.end; ++i)
                block.has_bar |= !f_.body[i].is_label && f_.body[i].inst.op == "bar";
            const Instruction *t = terminator(static_cast<std::size_t>(b));
            if (t && t->op == "bra") {
                const auto target = labels.find(t->operands.at(0).name);
                if (target == labels.end()) throw Error("branch to unknown label " + t->operands[0].name, t->line);
                block.next.push_back(target->second);
            }
            if ((!t || !t->guard.empty()) && b + 1 < count) block.next.push_back(b + 1);
        }
    }

    // Blocks that can be reached from `from` (exclusive, unless in a cycle),
    // not continuing past `stop`.
    std::vector<bool> reachable(int from, int stop = -1) const
    {
        std::vector<bool> seen(blocks_.size(), false);
        std::vector<int> work = blocks_[static_cast<std::size_t>(from)].next;
        while (!work.empty()) {
            const int b = work.back();
            work.pop_back();
            if (b == stop || seen[static_cast<std::size_t>(b)]) continue;
            seen[static_cast<std::size_t>(b)] = true;
            for (int n : blocks_[static_cast<std::size_t>(b)].next) work.push_back(n);
        }
        return seen;
    }

    void find_bars_ahead()
    {
        bar_ahead_.assign(blocks_.size(), false);
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t b = 0; b < blocks_.size(); ++b) {
                bool ahead = blocks_[b].has_bar;
                for (int n : blocks_[b].next) ahead |= bar_ahead_[static_cast<std::size_t>(n)];
                if (ahead && !bar_ahead_[b]) bar_ahead_[b] = changed = true;
            }
        }
    }

    // Whether block b does nothing but return.
    bool only_returns(int b) const
    {
        for (std::set<int> seen; seen.insert(b).second;) {
            const Block &block = blocks_[static_cast<std::size_t>(b)];
            const Instruction *t = terminator(static_cast<std::size_t>(b));
            for (std::size_t i = block.begin; i < block.end; ++i)
                if (!f_.body[i].is_label && &f_.body[i].inst != t) return false;
            if (t && is_return(*t) && t->guard.empty()) return true;
            if (block.next.size() != 1) return false;
            b = block.next[0];
        }
        return false;
    }

    // Early exits: conditional branches with a barrier ahead on one side only
    // and nothing but a return on the other. That edge is removed from the
    // graph, which then describes where exited threads go.
    void find_exits()
    {
        find_bars_ahead();
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const Instruction *t = terminator(b);
            if (!t || t->guard.empty()) continue;
            auto &next = blocks_[b].next;
            if (is_return(*t)) {
                if (next.size() == 1 && bar_ahead_[static_cast<std::size_t>(next[0])]) exits_[b] = -1;
                continue;
            }
            if (next.size() != 2) continue;
            for (std::size_t side = 0; side < 2; ++side) {
                if (!bar_ahead_[static_cast<std::size_t>(next[1 - side])] || !only_returns(next[side])) continue;
                exits_[b] = next[side];
                exit_is_taken_[b] = side == 0;
                next.erase(next.begin() + static_cast<std::ptrdiff_t>(side));
                break;
            }
        }
        for (auto &e : exits_)
            if (e.second == -1) exit_is_taken_[e.first] = true;
    }

    // ---- uniformity ------------------------------------------------------

    bool uniform_operand(const Operand &o) const
    {
        switch (o.kind) {
        case Kind::reg: return varying_.count(o.name) == 0;
        case Kind::special:
            return o.name.rfind("%ctaid", 0) == 0 || o.name.rfind("%ntid", 0) == 0 || o.name.rfind("%nctaid", 0) == 0 ||
                   o.name == "%gridid";
        case Kind::address: return o.base != Operand::Base::reg || varying_.count(o.name) == 0;
        case Kind::vector:
            return std::all_of(o.elems.begin(), o.elems.end(), [&](const Operand &e) { return uniform_operand(e); });
        default: return true;
        }
    }

    bool uniform_guard(const Instruction *in) const { return in->guard.empty() || varying_.count(in->guard) == 0; }

    // Whether the instruction gives every thread the same result when its
    // sources and guard are the same.
    bool uniform_result(const Instruction &in) const
    {
        static const std::set<std::string> impure = {"tex", "tld4", "suld", "atom", "shfl", "vote", "call"};
        if (impure.count(in.op)) return false;
        if (in.op == "ld" && !in.has("param") && !in.has("const")) return false;
        for (std::size_t i = 1; i < in.operands.size(); ++i)
            if (!uniform_operand(in.operands[i])) return false;
        return uniform_guard(&in);
    }

    static bool writes(const Instruction &in)
    {
        static const std::set<std::string> none = {"st", "red", "bra", "bar", "membar", "ret",
                                                   "exit", "call", "trap", "brkpt", "sust", "pmevent"};
        return !in.operands.empty() && none.count(in.op) == 0;
    }

    void mark_varying(const Operand &o, bool &changed)
    {
        if (o.kind == Kind::vector)
            for (const Operand &e : o.elems) mark_varying(e, changed);
        else if (o.kind == Kind::reg)
            changed |= varying_.insert(o.name).second;
    }

    // Immediate post-dominator of each block, -1 for the end of the kernel.
    void find_post_dominators()
    {
        const std::size_t n = blocks_.size();
        std::vector<std::set<int>> pdom(n);
        std::set<int> all;
        for (std::size_t b = 0; b < n; ++b) all.insert(static_cast<int>(b));
        for (std::size_t b = 0; b < n; ++b) pdom[b] = blocks_[b].next.empty() ? std::set<int>{static_cast<int>(b)} : all;
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t b = n; b-- > 0;) {
                if (blocks_[b].next.empty()) continue;
                std::set<int> common = pdom[static_cast<std::size_t>(blocks_[b].next[0])];
                for (int s : blocks_[b].next) {
                    std::set<int> both;
                    const auto &other = pdom[static_cast<std::size_t>(s)];
                    std::set_intersection(common.begin(), common.end(), other.begin(), other.end(),
                                          std::inserter(both, both.end()));
                    common.swap(both);
                }
                common.insert(static_cast<int>(b));
                if (common != pdom[b]) {
                    pdom[b].swap(common);
                    changed = true;
                }
            }
        }
        // The nearest is the one every other strict post-dominator post-dominates.
        ipdom_.assign(n, -1);
        for (std::size_t b = 0; b < n; ++b)
            for (int candidate : pdom[b])
                if (candidate != static_cast<int>(b) && pdom[static_cast<std::size_t>(candidate)].size() == pdom[b].size() - 1)
                    ipdom_[b] = candidate;
    }

    // varying_: registers that may differ between threads of a workgroup.
    // divergent_: blocks that only some of them may be executing.
    void find_uniform_registers()
    {
        varying_.clear();
        divergent_.assign(blocks_.size(), false);
        find_post_dominators();
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t b = 0; b < blocks_.size(); ++b) {
                for (std::size_t i = blocks_[b].begin; i < blocks_[b].end; ++i) {
                    if (f_.body[i].is_label) continue;
                    const Instruction &in = f_.body[i].inst;
                    if (!writes(in) || (!divergent_[b] && uniform_result(in))) continue;
                    mark_varying(in.operands[0], changed);
                    if (!in.pred_dest.empty()) changed |= varying_.insert(in.pred_dest).second;
                }
                const Instruction *t = terminator(b);
                if (!t || uniform_guard(t) || blocks_[b].next.size() < 2) continue;
                const std::vector<bool> region = reachable(static_cast<int>(b), ipdom_[b]);
                for (std::size_t r = 0; r < region.size(); ++r)
                    if (region[r] && !divergent_[r]) divergent_[r] = changed = true;
            }
        }
    }

    // ---- conditions ------------------------------------------------------

    // Whether some threads may return before a barrier in a form find_exits
    // does not recognize (with code before the return).
    bool other_exit() const
    {
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const Instruction *t = terminator(b);
            const auto &next = blocks_[b].next;
            if (!t || next.size() != 2 || uniform_guard(t) || ipdom_[b] != -1) continue;
            if (bar_ahead_[static_cast<std::size_t>(next[0])] != bar_ahead_[static_cast<std::size_t>(next[1])]) return true;
        }
        return false;
    }

    bool barrier_under_varying_branch() const
    {
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const Instruction *t = terminator(b);
            if (!t || blocks_[b].next.size() < 2 || uniform_guard(t)) continue;
            const std::vector<bool> region = reachable(static_cast<int>(b), ipdom_[b]);
            for (std::size_t r = 0; r < region.size(); ++r)
                if (region[r] && blocks_[r].has_bar) return true;
        }
        return false;
    }

    bool supported()
    {
        find_bars_ahead();
        affected_.assign(blocks_.size(), false);
        for (const auto &e : exits_) {
            const std::vector<bool> after = reachable(static_cast<int>(e.first));
            for (std::size_t b = 0; b < after.size(); ++b)
                if (after[b]) affected_[b] = true;
        }
        // An exit that is the only way out of a loop: nothing would end it.
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const std::vector<bool> after = reachable(static_cast<int>(b));
            bool ends = blocks_[b].next.empty();
            for (std::size_t r = 0; r < after.size(); ++r) ends |= after[r] && blocks_[r].next.empty();
            if (!ends) return false;
        }
        // A barrier only some threads reach: CUDA would not allow it, so the
        // uniformity analysis has probably lost track.
        if (barrier_under_varying_branch()) return false;
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            if (blocks_[b].has_bar && divergent_[b]) return false;
            if (!affected_[b] || !bar_ahead_[b]) continue;
            for (std::size_t i = blocks_[b].begin; i < blocks_[b].end; ++i) {
                // Exited threads would have a say in a vote. A shfl may read
                // one's register, which CUDA leaves undefined as well.
                const std::string &op = f_.body[i].inst.op;
                if (!f_.body[i].is_label && (op == "vote" || op == "call")) return false;
            }
            // Exited threads leave a loop with varying trip count by its
            // conditional backward branch (see rewrite).
            const Instruction *t = terminator(b);
            if (divergent_[b] && t && t->op == "bra" && t->guard.empty() && blocks_[b].next[0] <= static_cast<int>(b))
                return false;
        }
        return true;
    }

    // ---- rewriting -------------------------------------------------------

    void emit(Instruction in)
    {
        Statement s;
        s.inst = std::move(in);
        out_.push_back(std::move(s));
    }

    void emit_return_of_exited(int line)
    {
        Operand target;
        target.kind = Kind::symbol;
        target.name = kExitLabel;
        Instruction in = make("bra", {}, {target}, line);
        in.guard = kLive;
        in.guard_negated = true;
        emit(std::move(in));
    }

    // Instructions an exited thread must not execute: its registers may hold
    // anything, addresses included.
    static bool touches_memory(const Instruction &in)
    {
        static const std::set<std::string> ops = {"st", "atom", "red", "tex", "tld4", "suld", "sust"};
        if (ops.count(in.op)) return true;
        if (in.op != "ld" || in.has("param")) return false;
        return !in.has("const") || in.operands.at(1).base == Operand::Base::reg;
    }

    void emit_if_live(Instruction in)
    {
        if (in.guard.empty()) {
            in.guard = kLive;
        } else {
            Operand guard = pred_operand(in.guard);
            if (in.guard_negated) {
                emit(make("not", {"pred"}, {pred_operand(kGuard), guard}, in.line));
                guard = pred_operand(kGuard);
            }
            emit(make("and", {"pred"}, {pred_operand(kGuard), guard, pred_operand(kLive)}, in.line));
            in.guard = kGuard;
            in.guard_negated = false;
        }
        emit(std::move(in));
    }

    void rewrite()
    {
        Operand zero;
        zero.kind = Kind::imm;
        const int line = f_.line;
        emit(make("setp", {"eq", "u32"}, {pred_operand(kLive), zero, zero}, line));
        const auto bar_after = [&](std::size_t b) { // a barrier ahead of this block's end
            return std::any_of(blocks_[b].next.begin(), blocks_[b].next.end(),
                               [&](int n) { return bar_ahead_[static_cast<std::size_t>(n)]; });
        };
        // Blocks exited threads enter with no barrier left.
        std::vector<bool> past_bars(blocks_.size(), false);
        for (std::size_t b = 0; b < blocks_.size(); ++b)
            if ((affected_[b] || exits_.count(b)) && bar_after(b))
                for (int n : blocks_[b].next) past_bars[static_cast<std::size_t>(n)] = !bar_ahead_[static_cast<std::size_t>(n)];
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const Block &block = blocks_[b];
            const bool later = bar_after(b);
            std::size_t last_bar = block.end;
            for (std::size_t i = block.begin; i < block.end; ++i)
                if (!f_.body[i].is_label && f_.body[i].inst.op == "bar") last_bar = i;
            bool idle = affected_[b] && bar_ahead_[b]; // exited threads run along here
            bool leave = past_bars[b];
            for (std::size_t i = block.begin; i < block.end; ++i) {
                const Statement &s = f_.body[i];
                if (s.is_label) {
                    out_.push_back(s);
                    continue;
                }
                const Instruction &in = s.inst;
                if (leave) {
                    emit_return_of_exited(in.line);
                    leave = false;
                }
                if (exits_.count(b) && i + 1 == block.end) {
                    emit_exit(b, in);
                } else if (idle && touches_memory(in)) {
                    emit_if_live(in);
                } else if (idle && in.op == "bra" && !in.guard.empty() && divergent_[b] && block.next.size() == 2 &&
                           block.next[0] <= static_cast<int>(b)) {
                    emit_if_live(in); // a backward branch: leave the loop
                } else {
                    emit(in);
                }
                if (i == last_bar && !later) {
                    idle = false;
                    leave = affected_[b];
                }
            }
        }
        Statement label;
        label.is_label = true;
        label.label = kExitLabel;
        out_.push_back(label);
        emit(make("ret", {}, {}, line));
        f_.body.swap(out_);
        RegDecl decl;
        decl.type = Type{'p', 1};
        decl.name = kLive;
        f_.regs.push_back(decl);
        decl.name = kGuard;
        f_.regs.push_back(decl);
    }

    // live = live && !(exit condition), and on to where the others go.
    void emit_exit(std::size_t b, const Instruction &in)
    {
        const bool exits_if_true = exit_is_taken_[b] != in.guard_negated;
        Operand stays = pred_operand(in.guard);
        if (exits_if_true) {
            emit(make("not", {"pred"}, {pred_operand(kGuard), stays}, in.line));
            stays = pred_operand(kGuard);
        }
        emit(make("and", {"pred"}, {pred_operand(kLive), pred_operand(kLive), stays}, in.line));
        if (!exit_is_taken_[b]) {
            Instruction jump = in;
            jump.guard.clear();
            jump.guard_negated = false;
            emit(std::move(jump));
        }
    }

    Function &f_;
    std::vector<Block> blocks_;
    std::map<std::size_t, int> exits_; // block -> returning successor (-1: the block's own ret)
    std::map<std::size_t, bool> exit_is_taken_;
    std::vector<bool> bar_ahead_, affected_, divergent_;
    std::vector<int> ipdom_;
    std::set<std::string> varying_;
    std::vector<Statement> out_;
};

} // namespace

EarlyExit keep_exited_threads(Function &function) { return Keeper(function).run(); }

} // namespace pxvk::ptx

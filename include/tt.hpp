#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "types.hpp"
#include "move.hpp"
#include "zobrist.hpp"

// -----------------------------------------------------------------------------
// TT Entry Flags (Alpha-Beta Bound Types)
// -----------------------------------------------------------------------------

enum class TTFlag : uint8_t {
    NONE        = 0,
    EXACT       = 1, // PV node (exact evaluation)
    LOWERBOUND  = 2, // Beta cutoff (fail-high: score >= beta)
    UPPERBOUND  = 3  // Fail-low (all moves failed: score <= alpha)
};

// -----------------------------------------------------------------------------
// Transposition Table Entry — what a probe returns
// -----------------------------------------------------------------------------

struct TTEntry {
    static constexpr int kMaxEval = 32'767;        // Evaluations saturate here
    static constexpr int kNoEval = -kMaxEval - 1;  // None was stored

    Key key{0};          // 64-bit Zobrist key of the position asked for
    Move bestMove{};     // Best move found at this node
    int score{0};        // Evaluation score
    int depth{0};        // Search depth
    TTFlag flag{TTFlag::NONE};
    int eval{kNoEval};   // Static evaluation, side to move's view
};

// -----------------------------------------------------------------------------
// Transposition Table Cache
// Clusters of four 16-byte entries, each cluster one cache line. The low key bits
// pick the cluster and the upper 48 verify the position within it
// -----------------------------------------------------------------------------

class TranspositionTable {
public:
    static constexpr size_t kClusterSize = 4;

    TranspositionTable(size_t mbSize = 16) {
        resize(mbSize);
    }

    void resize(size_t mbSize) {
        size_t bytes = mbSize * 1024 * 1024;
        size_t clusterCount = bytes / sizeof(Cluster);

        // Round down to power of 2 for fast bitwise indexing (index = key & mask)
        size_t pow2Count = 1;
        while (pow2Count * 2 <= clusterCount) {
            pow2Count *= 2;
        }

        // Allocate before releasing: if this throws, the old table is still intact
        std::vector<Cluster> next(pow2Count);
        table_.swap(next);
        mask_ = pow2Count - 1;
    }

    size_t entryCount() const { return table_.size() * kClusterSize; }

    void clear() {
        std::fill(table_.begin(), table_.end(), Cluster{});
        generation_ = 0;
    }

    // Once per search: what earlier searches stored becomes cheaper to replace
    void newSearch() { generation_ = (generation_ + 1) & kGenerationMask; }

    // Fetches the cluster of 'key' ahead of its probe
    void prefetch([[maybe_unused]] Key key) const {
#if defined(__GNUC__)
        __builtin_prefetch(&table_[key & mask_]);
#endif
    }

    void store(Key key, Move bestMove, int score, int depth, TTFlag flag,
               int eval = TTEntry::kNoEval) {
        Cluster& cluster = table_[key & mask_];
        const auto storedDepth = static_cast<uint8_t>(std::clamp(depth, 0, kMaxDepth));
        if (eval != TTEntry::kNoEval) {
            eval = std::clamp(eval, -TTEntry::kMaxEval, TTEntry::kMaxEval);
        }

        Slot* slot = find(cluster, key);
        if (slot) {
            // Keep a clearly deeper result of this search rather than a shallow one
            if (slot->generation() == generation_ && storedDepth + kKeepMargin < slot->depth) {
                return;
            }
            if (bestMove.isNull()) bestMove = slot->move;
            if (eval == TTEntry::kNoEval) eval = slot->eval;
        } else {
            slot = &victim(cluster);
        }

        *slot = Slot{highBits(key),
                     lowBits(key),
                     bestMove,
                     score,
                     static_cast<int16_t>(eval),
                     storedDepth,
                     static_cast<uint8_t>(generation_ << 2 | static_cast<int>(flag))};
    }

    bool probe(Key key, TTEntry& entry) const {
        const Cluster& cluster = table_[key & mask_];
        for (const Slot& slot : cluster.slots) {
            if (slot.matches(key)) {
                entry = {key, slot.move, slot.score, slot.depth, slot.flag(), slot.eval};
                return true;
            }
        }
        return false;
    }

private:
    static constexpr int kMaxDepth = 255;
    static constexpr int kKeepMargin = 3;  // Plies by which "clearly deeper" is meant
    static constexpr int kAgeWeight = 4;   // Plies of depth that one search of age costs
    static constexpr int kGenerationMask = 63;  // Six bits, above the two of the bound

    static uint32_t highBits(Key key) { return static_cast<uint32_t>(key >> 32); }
    static uint16_t lowBits(Key key) { return static_cast<uint16_t>(key >> 16); }

    struct Slot {
        uint32_t keyHigh{0};
        uint16_t keyLow{0};
        Move move{};
        int32_t score{0};  // Mate scores do not fit in 16 bits
        int16_t eval{0};
        uint8_t depth{0};
        uint8_t genBound{0};  // Zero: the slot is empty

        TTFlag flag() const { return static_cast<TTFlag>(genBound & 3); }
        int generation() const { return genBound >> 2; }
        bool matches(Key key) const {
            return keyHigh == highBits(key) && keyLow == lowBits(key) && flag() != TTFlag::NONE;
        }
    };
    static_assert(sizeof(Slot) == 16);

    struct alignas(64) Cluster {
        Slot slots[kClusterSize];
    };
    static_assert(sizeof(Cluster) == 64);

    static Slot* find(Cluster& cluster, Key key) {
        for (Slot& slot : cluster.slots) {
            if (slot.matches(key)) return &slot;
        }
        return nullptr;
    }

    // An empty slot, or else the one with the least depth once age is counted against it
    Slot& victim(Cluster& cluster) const {
        Slot* worst = nullptr;
        int worstValue = 0;
        for (Slot& slot : cluster.slots) {
            if (slot.flag() == TTFlag::NONE) return slot;
            const int age = (generation_ - slot.generation()) & kGenerationMask;
            const int value = slot.depth - kAgeWeight * age;
            if (!worst || value < worstValue) {
                worst = &slot;
                worstValue = value;
            }
        }
        return *worst;
    }

    std::vector<Cluster> table_{};
    size_t mask_{0};
    int generation_{0};
};

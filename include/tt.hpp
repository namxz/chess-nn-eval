#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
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
// pick the cluster and the upper 48 verify the position within it.
//
// Several threads may probe and store at once without locks. An entry is two words,
// each read and written whole: the data, and the key (with the move in its unused low
// bits) xor-ed with a mix of the data. Words of two different writes fail the key check,
// so a torn entry reads as absent. resize, clear and newSearch need the table to itself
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
        for (Cluster& cluster : table_) {
            for (Slot& slot : cluster.slots) slot.write(0, Data{});
        }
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

        Entry old;
        Slot* slot = find(cluster, key, old);
        if (slot) {
            // Keep a clearly deeper result of this search rather than a shallow one
            if (old.data.generation() == generation_ &&
                storedDepth + kKeepMargin < old.data.depth) {
                return;
            }
            if (bestMove.isNull()) bestMove = old.move;
            if (eval == TTEntry::kNoEval) eval = old.data.eval;
        } else {
            slot = &victim(cluster);
        }

        slot->write((key & kKeyMask) | bestMove.raw(),
                    Data{score, static_cast<int16_t>(eval), storedDepth,
                         static_cast<uint8_t>(generation_ << 2 | static_cast<int>(flag))});
    }

    bool probe(Key key, TTEntry& entry) const {
        const Cluster& cluster = table_[key & mask_];
        for (const Slot& slot : cluster.slots) {
            const Entry read = slot.read();
            if (read.matches(key)) {
                entry = {key,           read.move,        read.data.score,
                         read.data.depth, read.data.flag(), read.data.eval};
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

    static constexpr Key kKeyMask = ~Key{0xFFFF};  // The bits of the key that are kept
    // Odd, so that the product differs wherever the data does; it carries low bits
    // upwards, into the part that is checked
    static constexpr uint64_t kDataMix = 0x9E3779B97F4A7C15;

    struct Data {
        int32_t score{0};  // Mate scores do not fit in 16 bits
        int16_t eval{0};
        uint8_t depth{0};
        uint8_t genBound{0};  // Zero: the slot is empty

        TTFlag flag() const { return static_cast<TTFlag>(genBound & 3); }
        int generation() const { return genBound >> 2; }
    };
    static_assert(sizeof(Data) == sizeof(uint64_t));

    // One reading of a slot, taken apart
    struct Entry {
        Key key{0};  // Only the bits in kKeyMask mean anything
        Move move{};
        Data data{};

        bool matches(Key wanted) const {
            return ((key ^ wanted) & kKeyMask) == 0 && data.flag() != TTFlag::NONE;
        }
    };

    // Relaxed: only each word has to be whole, and matches() tells whether they belong
    // together. These compile to plain loads and stores
    struct Slot {
        std::atomic<uint64_t> check{0};
        std::atomic<uint64_t> data{0};

        Entry read() const {
            const uint64_t bits = data.load(std::memory_order_relaxed);
            const uint64_t word = check.load(std::memory_order_relaxed) ^ (bits * kDataMix);
            return {word, std::bit_cast<Move>(static_cast<uint16_t>(word)),
                    std::bit_cast<Data>(bits)};
        }

        void write(uint64_t word, const Data& value) {
            const auto bits = std::bit_cast<uint64_t>(value);
            data.store(bits, std::memory_order_relaxed);
            check.store(word ^ (bits * kDataMix), std::memory_order_relaxed);
        }
    };
    static_assert(sizeof(Slot) == 16);
    static_assert(std::atomic<uint64_t>::is_always_lock_free);

    struct alignas(64) Cluster {
        Slot slots[kClusterSize];
    };
    static_assert(sizeof(Cluster) == 64);

    // The slot holding 'key', with what was read from it
    static Slot* find(Cluster& cluster, Key key, Entry& found) {
        for (Slot& slot : cluster.slots) {
            found = slot.read();
            if (found.matches(key)) return &slot;
        }
        return nullptr;
    }

    // An empty slot, or else the one with the least depth once age is counted against it
    Slot& victim(Cluster& cluster) const {
        Slot* worst = nullptr;
        int worstValue = 0;
        for (Slot& slot : cluster.slots) {
            const Data data = slot.read().data;
            if (data.flag() == TTFlag::NONE) return slot;
            const int age = (generation_ - data.generation()) & kGenerationMask;
            const int value = data.depth - kAgeWeight * age;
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

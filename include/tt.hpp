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
// Transposition Table Entry
// -----------------------------------------------------------------------------

struct TTEntry {
    Key key{0};          // 64-bit Zobrist key (for collision verification)
    Move bestMove{};     // Best move found at this node
    int score{0};        // Evaluation score
    int depth{0};        // Search depth
    TTFlag flag{TTFlag::NONE};
};

// -----------------------------------------------------------------------------
// Transposition Table Cache
// -----------------------------------------------------------------------------

class TranspositionTable {
public:
    TranspositionTable(size_t mbSize = 16) {
        resize(mbSize);
    }

    void resize(size_t mbSize) {
        size_t bytes = mbSize * 1024 * 1024;
        size_t entryCount = bytes / sizeof(TTEntry);

        // Round down to power of 2 for fast bitwise indexing (index = key & mask)
        size_t pow2Count = 1;
        while (pow2Count * 2 <= entryCount) {
            pow2Count *= 2;
        }

        // Allocate before releasing: if this throws, the old table is still intact
        std::vector<TTEntry> next(pow2Count);
        table_.swap(next);
        mask_ = pow2Count - 1;
    }

    size_t entryCount() const { return table_.size(); }

    void clear() {
        std::fill(table_.begin(), table_.end(), TTEntry{});
    }

    void store(Key key, Move bestMove, int score, int depth, TTFlag flag) {
        size_t index = key & mask_;

        // Quiescence (depth 0) stores so often that it would push out the searches
        if (depth == 0 && table_[index].depth > 0 && table_[index].key != key) return;

        // Replace entry if new search was deeper or previous entry is stale
        if (depth >= table_[index].depth || table_[index].key != key) {
            table_[index].key = key;
            table_[index].bestMove = bestMove;
            table_[index].score = score;
            table_[index].depth = depth;
            table_[index].flag = flag;
        }
    }

    bool probe(Key key, TTEntry& entry) const {
        size_t index = key & mask_;
        if (table_[index].key == key && table_[index].flag != TTFlag::NONE) {
            entry = table_[index];
            return true;
        }
        return false;
    }

private:
    std::vector<TTEntry> table_{};
    size_t mask_{0};
};

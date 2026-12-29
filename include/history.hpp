#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "types.hpp"

// -----------------------------------------------------------------------------
// History statistics for move ordering
// -----------------------------------------------------------------------------

// History "gravity": the closer an entry is to the limit, the less it moves, so it
// never leaves +-kMaxHistory
constexpr int kMaxHistory = 16'384;
static_assert(kMaxHistory <= INT16_MAX);

inline int gravityUpdate(int entry, int bonus) {
    bonus = std::clamp(bonus, -kMaxHistory, kMaxHistory);
    return entry + bonus - entry * std::abs(bonus) / kMaxHistory;
}

inline void addBonus(int16_t& entry, int bonus) {
    entry = static_cast<int16_t>(gravityUpdate(entry, bonus));
}

// One entry per moving piece and target square
using PieceToHistory = std::array<std::array<int16_t, 64>, 12>;

// Continuation history (how good a move is after an earlier one) and capture history.
// Some 1.2 MB, so on the heap
class MoveHistories {
public:
    MoveHistories() : continuation_(kPieces * kSquares), capture_(kPieces) {}

    // The table for moves that follow 'piece' arriving on 'to'
    PieceToHistory& after(Piece piece, Square to) {
        return continuation_[index(piece) * kSquares + static_cast<size_t>(to)];
    }
    const PieceToHistory& after(Piece piece, Square to) const {
        return const_cast<MoveHistories*>(this)->after(piece, to);
    }

    // 'piece' taking a 'victim' on 'to'
    int16_t& capture(Piece piece, Square to, PieceType victim) {
        return capture_[index(piece)][static_cast<size_t>(to)][static_cast<size_t>(victim)];
    }
    int capture(Piece piece, Square to, PieceType victim) const {
        return const_cast<MoveHistories*>(this)->capture(piece, to, victim);
    }

    // Halves everything, so that a new search trusts the last one less
    void age() {
        forEach([](int16_t& entry) { entry = static_cast<int16_t>(entry >> 1); });
    }

    void clear() {
        forEach([](int16_t& entry) { entry = 0; });
    }

private:
    static constexpr size_t kPieces = 12;
    static constexpr size_t kSquares = 64;
    static constexpr size_t kVictims = 6;  // By PieceType

    static size_t index(Piece piece) { return static_cast<size_t>(piece); }

    template <typename F>
    void forEach(F apply) {
        for (PieceToHistory& table : continuation_) {
            for (auto& byPiece : table) {
                for (int16_t& entry : byPiece) apply(entry);
            }
        }
        for (auto& byTo : capture_) {
            for (auto& byVictim : byTo) {
                for (int16_t& entry : byVictim) apply(entry);
            }
        }
    }

    std::vector<PieceToHistory> continuation_;
    std::vector<std::array<std::array<int16_t, kVictims>, kSquares>> capture_;
};

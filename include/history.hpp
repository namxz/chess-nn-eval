#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "board.hpp"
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

// -----------------------------------------------------------------------------
// Correction history: how far searches have ended from the static evaluation, on
// average, in positions with the same pawns, the same white and the same black pieces.
// Half their sum is used, so a difference that all three agree on counts one and a half times
// -----------------------------------------------------------------------------

class CorrectionHistory {
public:
    static constexpr int kMaxCorrection = 48;  // Centipawns, from all tables together

    CorrectionHistory() : entries_(kTables * 2 * kSize) {}

    // What to add to the static evaluation of 'board', for its side to move
    int correction(const Board& board) const {
        int sum = 0;
        for (const size_t slot : slots(board)) sum += entries_[slot];
        return sum / (2 * kGrain);
    }

    // Moves the averages towards 'difference', a search score less the evaluation
    void update(const Board& board, int difference, int depth) {
        const int target = std::clamp(difference, -kMaxDifference, kMaxDifference) * kGrain;
        const int weight = std::clamp(depth + 1, 1, kMaxWeight);  // Deeper scores count more
        for (const size_t slot : slots(board)) {
            const int moved =
                (entries_[slot] * (kWeightScale - weight) + target * weight) / kWeightScale;
            entries_[slot] = static_cast<int16_t>(std::clamp(moved, -kMaxEntry, kMaxEntry));
        }
    }

    void clear() { std::fill(entries_.begin(), entries_.end(), int16_t{0}); }

private:
    static constexpr size_t kTables = 3;
    static constexpr int kIndexBits = 14;
    static constexpr size_t kSize = size_t{1} << kIndexBits;  // Per table and side to move
    static constexpr int kGrain = 256;                        // Entry units per centipawn
    static constexpr int kWeightScale = 256;
    static constexpr int kMaxWeight = 16;
    static constexpr int kMaxDifference = 400;
    static constexpr int kMaxEntry = kMaxCorrection * 2 * kGrain / static_cast<int>(kTables);
    static_assert(kMaxEntry <= INT16_MAX);

    // Multiplies the board's bits into one number whose top bits depend on all of them
    static uint64_t mixed(uint64_t hash, uint64_t bits) {
        hash = (hash ^ bits) * 0x9E3779B97F4A7C15ULL;
        return hash ^ (hash >> 32);
    }

    static std::array<size_t, kTables> slots(const Board& board) {
        const auto pieces = [&](Colour c) {
            uint64_t hash = 0;
            for (PieceType pt : {PieceType::KNIGHT, PieceType::BISHOP, PieceType::ROOK,
                                 PieceType::QUEEN, PieceType::KING}) {
                hash = mixed(hash, board.pieces(c, pt));
            }
            return hash;
        };
        const uint64_t pawns = mixed(mixed(0, board.pieces(Colour::WHITE, PieceType::PAWN)),
                                     board.pieces(Colour::BLACK, PieceType::PAWN));
        const size_t side = board.sideToMove() == Colour::WHITE ? 0 : kSize;
        const auto slot = [&](size_t table, uint64_t hash) {
            return table * 2 * kSize + side + static_cast<size_t>(hash >> (64 - kIndexBits));
        };
        return {slot(0, pawns), slot(1, pieces(Colour::WHITE)), slot(2, pieces(Colour::BLACK))};
    }

    std::vector<int16_t> entries_;
};

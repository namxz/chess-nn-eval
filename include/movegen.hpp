#pragma once

#include "types.hpp"
#include "bitboard.hpp"
#include "board.hpp"
#include "move.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

// -----------------------------------------------------------------------------
// MoveList — Stack-allocated array for ultra-fast move storage
// -----------------------------------------------------------------------------

class MoveList {
public:
    static constexpr size_t MAX_MOVES = 256; // Max legal moves in any chess position is 218

    MoveList() = default;

    void push_back(Move m) {
        if (count_ < MAX_MOVES) {
            moves_[count_++] = m;
        }
    }

    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    void clear() { count_ = 0; }

    Move operator[](size_t index) const { return moves_[index]; }
    Move& operator[](size_t index) { return moves_[index]; }

    const Move* begin() const { return moves_.data(); }
    const Move* end() const { return moves_.data() + count_; }
    Move* begin() { return moves_.data(); }
    Move* end() { return moves_.data() + count_; }

private:
    std::array<Move, MAX_MOVES> moves_{};
    size_t count_{0};
};

// -----------------------------------------------------------------------------
// Attack Table & Move Generation API
// -----------------------------------------------------------------------------

// Precomputes attack tables for Knights, Kings, and Pawns at startup
void initAttackTables();

Bitboard pawnAttacks(Colour c, Square s);
Bitboard knightAttacks(Square s);
Bitboard kingAttacks(Square s);
Bitboard bishopAttacks(Square s, Bitboard occupied);
Bitboard rookAttacks(Square s, Bitboard occupied);
Bitboard queenAttacks(Square s, Bitboard occupied);

bool isSquareAttacked(const Board& board, Square s, Colour attacker);

void generatePseudoLegalMoves(const Board& board, MoveList& moveList);
void generateLegalMoves(const Board& board, MoveList& moveList);

bool isInCheck(const Board& board, Colour c);
void generateCaptures(const Board& board, MoveList& moveList);


// Perft (Performance Test) — Counts total leaf nodes at a given depth
std::uint64_t perft(Board& board, int depth);

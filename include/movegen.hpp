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

// Precomputes all attack tables. Runs by itself at startup (see bitboard.hpp);
// calling it again does nothing
void initAttackTables();

// Table storage, filled by initAttackTables(). Read it through the lookups below
namespace attack_tables {

// "Fancy" magic bitboard: the blockers that matter are hashed into a slice of a shared table
struct Magic {
    Bitboard mask;  // Squares whose occupancy changes the attacks (board edges excluded)
    Bitboard magic;
    const Bitboard* attacks;
    int shift;

    Bitboard lookup(Bitboard occupied) const {
        return attacks[((occupied & mask) * magic) >> shift];
    }
};

extern std::array<std::array<Bitboard, 64>, 2> pawn;
extern std::array<Bitboard, 64> knight;
extern std::array<Bitboard, 64> king;
extern std::array<Magic, 64> bishop;
extern std::array<Magic, 64> rook;

}  // namespace attack_tables

inline Bitboard pawnAttacks(Colour c, Square s) {
    return attack_tables::pawn[static_cast<size_t>(c)][static_cast<size_t>(s)];
}

inline Bitboard knightAttacks(Square s) {
    return attack_tables::knight[static_cast<size_t>(s)];
}

inline Bitboard kingAttacks(Square s) {
    return attack_tables::king[static_cast<size_t>(s)];
}

inline Bitboard bishopAttacks(Square s, Bitboard occupied) {
    return attack_tables::bishop[static_cast<size_t>(s)].lookup(occupied);
}

inline Bitboard rookAttacks(Square s, Bitboard occupied) {
    return attack_tables::rook[static_cast<size_t>(s)].lookup(occupied);
}

inline Bitboard queenAttacks(Square s, Bitboard occupied) {
    return bishopAttacks(s, occupied) | rookAttacks(s, occupied);
}

// Pieces of 'attacker' that attack 's' when sliders are blocked by 'occupied'. A piece
// left out of 'occupied' is still reported
Bitboard attackersTo(const Board& board, Square s, Colour attacker, Bitboard occupied);

bool isSquareAttacked(const Board& board, Square s, Colour attacker);
// Same, with sliders blocked by 'occupied' instead of the pieces on the board
bool isSquareAttacked(const Board& board, Square s, Colour attacker, Bitboard occupied);

void generatePseudoLegalMoves(const Board& board, MoveList& moveList);
void generateLegalMoves(const Board& board, MoveList& moveList);

bool isInCheck(const Board& board, Colour c);
void generateCaptures(const Board& board, MoveList& moveList);


// Perft (Performance Test) — Counts total leaf nodes at a given depth
std::uint64_t perft(Board& board, int depth);

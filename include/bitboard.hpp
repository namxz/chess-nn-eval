#pragma once

#include <bit>

#include "types.hpp"

// Fills the attack tables (see movegen.hpp)
void initAttackTables();

// An inline variable is initialised before any later global of every translation unit
// that includes it, so even a global Board (its FEN check looks up attacks) is safe
inline const bool kAttackTablesReady = (initAttackTables(), true);

// -----------------------------------------------------------------------------
// Rank and File Masks (64-bit constants)
// -----------------------------------------------------------------------------

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = FILE_A << 1;
constexpr Bitboard FILE_C = FILE_A << 2;
constexpr Bitboard FILE_D = FILE_A << 3;
constexpr Bitboard FILE_E = FILE_A << 4;
constexpr Bitboard FILE_F = FILE_A << 5;
constexpr Bitboard FILE_G = FILE_A << 6;
constexpr Bitboard FILE_H = FILE_A << 7;

constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8;
constexpr Bitboard RANK_3 = RANK_1 << 16;
constexpr Bitboard RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32;
constexpr Bitboard RANK_6 = RANK_1 << 40;
constexpr Bitboard RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;

// -----------------------------------------------------------------------------
// Basic Bit Manipulation
// -----------------------------------------------------------------------------

constexpr Bitboard squareBB(Square s) {
    return 1ULL << static_cast<int>(s);
}

constexpr void setBit(Bitboard& b, Square s) {
    b |= squareBB(s);
}

constexpr void clearBit(Bitboard& b, Square s) {
    b &= ~squareBB(s);
}

constexpr bool testBit(Bitboard b, Square s) {
    return (b & squareBB(s)) != 0;
}

// -----------------------------------------------------------------------------
// Advanced Bit Manipulation (inline: these sit in the hottest loops)
// -----------------------------------------------------------------------------

// Returns the number of set bits (1s) in a bitboard
inline int popcount(Bitboard b) { return std::popcount(b); }

// Returns the index of the Least Significant Bit (lowest square with a 1 bit)
inline Square lsb(Bitboard b) {
    if (b == 0) return Square::SQ_NONE;
    return static_cast<Square>(std::countr_zero(b));
}

// Returns the index of the Most Significant Bit (highest square with a 1 bit)
inline Square msb(Bitboard b) {
    if (b == 0) return Square::SQ_NONE;
    return static_cast<Square>(63 - std::countl_zero(b));
}

// Returns the LSB AND clears it from the bitboard
inline Square popLsb(Bitboard& b) {
    Square s = lsb(b);
    if (s != Square::SQ_NONE) {
        b &= (b - 1);
    }
    return s;
}

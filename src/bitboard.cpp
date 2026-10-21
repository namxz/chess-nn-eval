#include "../include/bitboard.hpp"

#include <bit>

int popcount(Bitboard b) { return std::popcount(b); }

Square lsb(Bitboard b) {
    if (b == 0) return Square::SQ_NONE;
    return static_cast<Square>(std::countr_zero(b));
}

Square msb(Bitboard b) {
    if (b == 0) return Square::SQ_NONE;
    return static_cast<Square>(63 - std::countl_zero(b));
}

Square popLsb(Bitboard& b) {
    Square s = lsb(b);
    if (s != Square::SQ_NONE) {
        b &= (b - 1);
    }
    return s;
}

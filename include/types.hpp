#pragma once

#include <cstdint>

// -----------------------------------------------------------------------------
// Fundamental Types
// -----------------------------------------------------------------------------

using Bitboard = std::uint64_t;

// The enums are one byte each: the search copies a Board (64 pieces) for every move

enum class Square : std::uint8_t {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64
};

enum class Colour : std::uint8_t {
    WHITE,
    BLACK,
    NONE
};

enum class PieceType : std::uint8_t {
    PAWN,
    KNIGHT,
    BISHOP,
    ROOK,
    QUEEN,
    KING,
    NONE
};

enum class Piece : std::uint8_t {
    W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    NONE
};

enum class CastlingRights : uint8_t {
    NONE       = 0,
    WHITE_OO   = 1 << 0, // Kingside
    WHITE_OOO  = 1 << 1, // Queenside
    BLACK_OO   = 1 << 2, // Kingside
    BLACK_OOO  = 1 << 3, // Queenside
    ALL        = WHITE_OO | WHITE_OOO | BLACK_OO | BLACK_OOO
};

// Bitwise operators for CastlingRights
constexpr CastlingRights operator|(CastlingRights a, CastlingRights b) {
    return static_cast<CastlingRights>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr CastlingRights operator&(CastlingRights a, CastlingRights b) {
    return static_cast<CastlingRights>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

constexpr CastlingRights operator~(CastlingRights a) {
    return static_cast<CastlingRights>(~static_cast<uint8_t>(a));
}

constexpr CastlingRights& operator|=(CastlingRights& a, CastlingRights b) {
    return a = a | b;
}

constexpr CastlingRights& operator&=(CastlingRights& a, CastlingRights b) {
    return a = a & b;
}

// -----------------------------------------------------------------------------
// Helper Functions
// -----------------------------------------------------------------------------

constexpr int fileOf(Square s) {
    return static_cast<int>(s) & 7; // File 0 (A) to 7 (H)
}

constexpr int rankOf(Square s) {
    return static_cast<int>(s) >> 3; // Rank 0 (1) to 7 (8)
}

constexpr Square makeSquare(int file, int rank) {
    return static_cast<Square>((rank << 3) | file);
}

constexpr Colour flip(Colour c) {
    return c == Colour::WHITE ? Colour::BLACK : Colour::WHITE;
}

constexpr PieceType typeOf(Piece p) {
    if (p == Piece::NONE) return PieceType::NONE;
    return static_cast<PieceType>(static_cast<int>(p) % 6);
}

constexpr Colour colourOf(Piece p) {
    if (p == Piece::NONE) return Colour::NONE;
    return static_cast<Colour>(static_cast<int>(p) / 6);
}

constexpr Piece makePiece(Colour c, PieceType pt) {
    if (c == Colour::NONE || pt == PieceType::NONE) return Piece::NONE;
    return static_cast<Piece>(static_cast<int>(c) * 6 + static_cast<int>(pt));
}

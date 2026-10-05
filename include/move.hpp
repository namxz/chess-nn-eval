#pragma once

#include <cstdint>

#include "types.hpp"


// -----------------------------------------------------------------------------
// Move Flag Encoding (4 bits: values 0 to 15)
// -----------------------------------------------------------------------------

enum class MoveFlag : uint16_t {
    QUIET = 0,
    DOUBLE_PAWN_PUSH = 1,
    KING_CASTLE = 2,
    QUEEN_CASTLE = 3,
    CAPTURE = 4,
    EN_PASSANT = 5,
    PROMOTION_KNIGHT = 8,
    PROMOTION_BISHOP = 9,
    PROMOTION_ROOK = 10,
    PROMOTION_QUEEN = 11,
    PROMOTION_KNIGHT_CAPTURE = 12,
    PROMOTION_BISHOP_CAPTURE = 13,
    PROMOTION_ROOK_CAPTURE = 14,
    PROMOTION_QUEEN_CAPTURE = 15
};

// -----------------------------------------------------------------------------
// Packed 16-bit Move Class
// -----------------------------------------------------------------------------

class Move {
public:
    constexpr Move() : move_(0) {}

    constexpr Move(Square from, Square to, MoveFlag flag = MoveFlag::QUIET)
        : move_(static_cast<uint16_t>(
                    (static_cast<uint16_t>(from) & 0x3F) |
                    ((static_cast<uint16_t>(to) & 0x3F) << 6) |
                    ((static_cast<uint16_t>(flag) & 0x0F) << 12))) {}

    // Extractors
    constexpr Square from() const {
        return static_cast<Square>(move_ & 0x3F); // Extract bits 0..5
    }

    constexpr Square to() const {
        return static_cast<Square>((move_ >> 6) & 0x3F); // Extract bits 6..11
    }

    constexpr MoveFlag flag() const {
        return static_cast<MoveFlag>((move_ >> 12) & 0x0F); // Extract bits 12..15
    }

    constexpr uint16_t raw() const { return move_; }
    constexpr bool isNull() const { return move_ == 0; }

    // Helper queries
    constexpr bool isCapture() const {
        uint16_t f = static_cast<uint16_t>(flag());
        return (f & 4) != 0; // CAPTURE (4), EN_PASSANT (5), or PROMOTION_*_CAPTURE (12..15)
    }

    constexpr bool isPromotion() const {
        uint16_t f = static_cast<uint16_t>(flag());
        return (f & 8) != 0; // All promotion flags (8..15) have bit 3 set
    }

    constexpr PieceType promotionPieceType() const {
        if (!isPromotion()) return PieceType::NONE;
        uint16_t offset = static_cast<uint16_t>(flag()) & 3; // 0=KNIGHT, 1=BISHOP, 2=ROOK, 3=QUEEN
        return static_cast<PieceType>(static_cast<int>(PieceType::KNIGHT) + offset);
    }

    constexpr bool operator==(const Move& other) const { return move_ == other.move_; }
    constexpr bool operator!=(const Move& other) const { return move_ != other.move_; }

private:
    uint16_t move_{0};
};

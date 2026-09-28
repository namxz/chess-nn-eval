#include <gtest/gtest.h>
#include "types.hpp"
#include "bitboard.hpp"

// -----------------------------------------------------------------------------
// Type & Helper Function Tests
// -----------------------------------------------------------------------------

TEST(TypesTest, SquareCoordinates) {
    EXPECT_EQ(fileOf(Square::SQ_A1), 0);
    EXPECT_EQ(rankOf(Square::SQ_A1), 0);

    EXPECT_EQ(fileOf(Square::SQ_H8), 7);
    EXPECT_EQ(rankOf(Square::SQ_H8), 7);

    EXPECT_EQ(fileOf(Square::SQ_E4), 4);
    EXPECT_EQ(rankOf(Square::SQ_E4), 3);

    EXPECT_EQ(makeSquare(4, 3), Square::SQ_E4);
    EXPECT_EQ(makeSquare(0, 0), Square::SQ_A1);
    EXPECT_EQ(makeSquare(7, 7), Square::SQ_H8);
}

TEST(TypesTest, PieceDecomposition) {
    EXPECT_EQ(colourOf(Piece::W_PAWN), Colour::WHITE);
    EXPECT_EQ(typeOf(Piece::W_PAWN), PieceType::PAWN);

    EXPECT_EQ(colourOf(Piece::B_ROOK), Colour::BLACK);
    EXPECT_EQ(typeOf(Piece::B_ROOK), PieceType::ROOK);

    EXPECT_EQ(makePiece(Colour::WHITE, PieceType::KNIGHT), Piece::W_KNIGHT);
    EXPECT_EQ(makePiece(Colour::BLACK, PieceType::QUEEN), Piece::B_QUEEN);

    EXPECT_EQ(flip(Colour::WHITE), Colour::BLACK);
    EXPECT_EQ(flip(Colour::BLACK), Colour::WHITE);
}

TEST(TypesTest, CastlingBitwiseOps) {
    CastlingRights rights = CastlingRights::NONE;
    
    rights |= CastlingRights::WHITE_OO;
    EXPECT_TRUE((rights & CastlingRights::WHITE_OO) != CastlingRights::NONE);
    EXPECT_FALSE((rights & CastlingRights::BLACK_OO) != CastlingRights::NONE);

    rights |= CastlingRights::BLACK_OOO;
    EXPECT_TRUE((rights & CastlingRights::BLACK_OOO) != CastlingRights::NONE);
}

// -----------------------------------------------------------------------------
// Bitboard Operation & Utility Tests
// -----------------------------------------------------------------------------

TEST(BitboardTest, BasicManipulation) {
    Bitboard b = 0;
    
    EXPECT_FALSE(testBit(b, Square::SQ_E4));
    
    setBit(b, Square::SQ_E4);
    EXPECT_TRUE(testBit(b, Square::SQ_E4));
    EXPECT_EQ(b, squareBB(Square::SQ_E4));

    clearBit(b, Square::SQ_E4);
    EXPECT_FALSE(testBit(b, Square::SQ_E4));
    EXPECT_EQ(b, 0ULL);
}

TEST(BitboardTest, Popcount) {
    EXPECT_EQ(popcount(0ULL), 0);
    EXPECT_EQ(popcount(RANK_1), 8);
    EXPECT_EQ(popcount(FILE_A), 8);
    EXPECT_EQ(popcount(squareBB(Square::SQ_A1) | squareBB(Square::SQ_H8)), 2);
}

TEST(BitboardTest, LsbAndMsb) {
    EXPECT_EQ(lsb(0ULL), Square::SQ_NONE);
    EXPECT_EQ(msb(0ULL), Square::SQ_NONE);

    Bitboard b = squareBB(Square::SQ_C2) | squareBB(Square::SQ_F7);
    EXPECT_EQ(lsb(b), Square::SQ_C2);
    EXPECT_EQ(msb(b), Square::SQ_F7);
}

TEST(BitboardTest, PopLsb) {
    Bitboard b = squareBB(Square::SQ_A1) | squareBB(Square::SQ_D4) | squareBB(Square::SQ_H8);
    
    EXPECT_EQ(popLsb(b), Square::SQ_A1);
    EXPECT_EQ(popLsb(b), Square::SQ_D4);
    EXPECT_EQ(popLsb(b), Square::SQ_H8);
    EXPECT_EQ(b, 0ULL);
    EXPECT_EQ(popLsb(b), Square::SQ_NONE);
}

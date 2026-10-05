#include <gtest/gtest.h>
#include "board.hpp"
#include "movegen.hpp"
#include "move.hpp"

TEST(MoveTest, EncodingAndDecoding) {
    Move quietMove(Square::SQ_E2, Square::SQ_E4, MoveFlag::DOUBLE_PAWN_PUSH);
    EXPECT_EQ(quietMove.from(), Square::SQ_E2);
    EXPECT_EQ(quietMove.to(), Square::SQ_E4);
    EXPECT_EQ(quietMove.flag(), MoveFlag::DOUBLE_PAWN_PUSH);
    EXPECT_FALSE(quietMove.isCapture());
    EXPECT_FALSE(quietMove.isPromotion());

    Move captureMove(Square::SQ_E4, Square::SQ_D5, MoveFlag::CAPTURE);
    EXPECT_TRUE(captureMove.isCapture());
    EXPECT_FALSE(captureMove.isPromotion());

    Move promMove(Square::SQ_E7, Square::SQ_E8, MoveFlag::PROMOTION_QUEEN);
    EXPECT_TRUE(promMove.isPromotion());
    EXPECT_EQ(promMove.promotionPieceType(), PieceType::QUEEN);
}

TEST(MoveGenTest, AttackTables) {
    initAttackTables();

    // Knight in center (E4) has 8 attacks
    EXPECT_EQ(popcount(knightAttacks(Square::SQ_E4)), 8);
    // Knight in corner (A1) has 2 attacks
    EXPECT_EQ(popcount(knightAttacks(Square::SQ_A1)), 2);

    // King in center (E4) has 8 attacks
    EXPECT_EQ(popcount(kingAttacks(Square::SQ_E4)), 8);
    // King in corner (A1) has 3 attacks
    EXPECT_EQ(popcount(kingAttacks(Square::SQ_A1)), 3);
}

TEST(MoveGenTest, StartingPositionPerft) {
    Board board;
    board.setStartingPosition();

    // Mathematically verified standard Perft numbers for chess starting position:
    // Depth 1: 20 moves
    // Depth 2: 400 moves
    // Depth 3: 8,902 moves
    // Depth 4: 197,281 moves
    EXPECT_EQ(perft(board, 1), 20ULL);
    EXPECT_EQ(perft(board, 2), 400ULL);
    EXPECT_EQ(perft(board, 3), 8902ULL);
    EXPECT_EQ(perft(board, 4), 197281ULL);
}

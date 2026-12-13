#include <gtest/gtest.h>
#include "board.hpp"

TEST(BoardTest, StartingPosition) {
    Board board;

    EXPECT_EQ(board.sideToMove(), Colour::WHITE);
    EXPECT_EQ(board.castlingRights(), CastlingRights::ALL);
    EXPECT_EQ(board.enPassantSquare(), Square::SQ_NONE);
    EXPECT_EQ(board.halfmoveClock(), 0);
    EXPECT_EQ(board.fullmoveNumber(), 1);

    // 16 White pieces, 16 Black pieces = 32 total occupied squares
    EXPECT_EQ(popcount(board.pieces(Colour::WHITE)), 16);
    EXPECT_EQ(popcount(board.pieces(Colour::BLACK)), 16);
    EXPECT_EQ(popcount(board.occupied()), 32);

    // Verify key pieces on initial squares
    EXPECT_EQ(board.pieceAt(Square::SQ_E1), Piece::W_KING);
    EXPECT_EQ(board.pieceAt(Square::SQ_D1), Piece::W_QUEEN);
    EXPECT_EQ(board.pieceAt(Square::SQ_E8), Piece::B_KING);
    EXPECT_EQ(board.pieceAt(Square::SQ_D8), Piece::B_QUEEN);
}

TEST(BoardTest, StartingPositionFenRoundtrip) {
    Board board;
    const std::string startFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    EXPECT_TRUE(board.setFen(startFen));
    EXPECT_EQ(board.toFen(), startFen);
}

TEST(BoardTest, ComplexFenParsing) {
    Board board;
    // Famous "Kiwipete" chess test position
    const std::string kiwipeteFen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

    EXPECT_TRUE(board.setFen(kiwipeteFen));
    EXPECT_EQ(board.toFen(), kiwipeteFen);

    EXPECT_EQ(board.sideToMove(), Colour::WHITE);
    EXPECT_EQ(board.castlingRights(), CastlingRights::ALL);
}

TEST(BoardTest, EnPassantAndPartialCastlingFen) {
    Board board;
    const std::string customFen = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w Kkq d6 0 2";

    EXPECT_TRUE(board.setFen(customFen));
    EXPECT_EQ(board.toFen(), customFen);

    EXPECT_EQ(board.enPassantSquare(), Square::SQ_D6);
    EXPECT_TRUE((board.castlingRights() & CastlingRights::WHITE_OO) != CastlingRights::NONE);
    EXPECT_FALSE((board.castlingRights() & CastlingRights::WHITE_OOO) != CastlingRights::NONE);
    EXPECT_EQ(board.fullmoveNumber(), 2);
}

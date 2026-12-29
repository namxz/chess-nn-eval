#include <gtest/gtest.h>

#include <random>

#include "board.hpp"
#include "movegen.hpp"
#include "zobrist.hpp"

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

TEST(ZobristTest, KeysMatchTheStandardGenerator) {
    std::mt19937_64 rng(1070372ULL);
    for (int p = 0; p < 12; ++p) {
        for (int sq = 0; sq < 64; ++sq) {
            ASSERT_EQ(Zobrist::pieceKey(static_cast<Piece>(p), static_cast<Square>(sq)), rng());
        }
    }
    for (int c = 0; c < 16; ++c) {
        ASSERT_EQ(Zobrist::castlingKey(static_cast<CastlingRights>(c)), rng());
    }
    for (int sq = 0; sq < 64; ++sq) {
        ASSERT_EQ(Zobrist::epKey(static_cast<Square>(sq)), rng());
    }
    EXPECT_EQ(Zobrist::sideKey(), rng());
}

TEST(ZobristTest, IncrementalKeyMatchesRecomputationInRandomGames) {
    const char* fens[] = {
        STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    };
    std::mt19937_64 rng(26);

    // Moves seen per flag, so that the test fails if a kind of move stops being covered
    int seen[16] = {};
    int rookCaptures = 0;  // Captures of a rook on its corner while a right still stands
    int nullMoves = 0;

    Board board;
    for (const char* fen : fens) {
        for (int game = 0; game < 200; ++game) {
            ASSERT_TRUE(board.setFen(fen));
            ASSERT_EQ(board.key(), Zobrist::computeHash(board)) << fen;

            for (int ply = 0; ply < 150; ++ply) {
                if (rng() % 10 == 0 && !isInCheck(board, board.sideToMove())) {
                    board.flipSideToMove();
                    ++nullMoves;
                    ASSERT_EQ(board.key(), Zobrist::computeHash(board)) << board.toFen();
                }

                MoveList moves;
                generateLegalMoves(board, moves);
                if (moves.empty()) break;
                Move m = moves[rng() % moves.size()];

                ++seen[static_cast<int>(m.flag())];
                Square to = m.to();
                if (board.castlingRights() != CastlingRights::NONE &&
                    typeOf(board.pieceAt(to)) == PieceType::ROOK &&
                    (to == Square::SQ_A1 || to == Square::SQ_H1 || to == Square::SQ_A8 ||
                     to == Square::SQ_H8)) {
                    ++rookCaptures;
                }

                board.makeMove(m);
                ASSERT_EQ(board.key(), Zobrist::computeHash(board)) << board.toFen();
            }
        }
    }

    for (int flag : {0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15}) {
        EXPECT_GT(seen[flag], 0) << "move flag " << flag;
    }
    EXPECT_GT(rookCaptures, 0);
    EXPECT_GT(nullMoves, 0);
}

TEST(ZobristTest, PutAndRemovePieceMaintainTheKey) {
    Board board;
    board.putPiece(Piece::W_QUEEN, Square::SQ_E4);
    EXPECT_EQ(board.key(), Zobrist::computeHash(board));
    board.putPiece(Piece::B_KNIGHT, Square::SQ_E4);  // Over an occupied square
    EXPECT_EQ(board.key(), Zobrist::computeHash(board));
    board.removePiece(Square::SQ_E4);
    EXPECT_EQ(board.key(), Zobrist::computeHash(board));
}

TEST(ZobristTest, RejectedFenLeavesTheKeyUnchanged) {
    Board board;
    const Key before = board.key();
    EXPECT_FALSE(board.setFen("not a fen"));
    // Fails only at the final check, after the whole position has been parsed
    EXPECT_FALSE(board.setFen("4k3/8/8/8/8/8/8/r3K3 b - - 0 1"));
    EXPECT_EQ(board.key(), before);
}

TEST(ZobristTest, TranspositionsShareAKey) {
    Board first;
    first.makeMove(Move(Square::SQ_G1, Square::SQ_F3));
    first.makeMove(Move(Square::SQ_G8, Square::SQ_F6));
    first.makeMove(Move(Square::SQ_B1, Square::SQ_C3));

    Board second;
    second.makeMove(Move(Square::SQ_B1, Square::SQ_C3));
    second.makeMove(Move(Square::SQ_G8, Square::SQ_F6));
    second.makeMove(Move(Square::SQ_G1, Square::SQ_F3));

    Board parsed;
    ASSERT_TRUE(parsed.setFen("rnbqkb1r/pppppppp/5n2/8/8/2N2N2/PPPPPPPP/R1BQKB1R b KQkq - 3 2"));

    EXPECT_EQ(first.key(), second.key());
    EXPECT_EQ(first.key(), parsed.key());
}

TEST(ZobristTest, EnPassantCountsOnlyIfAPawnCanTake) {
    Board board;
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/4P3/4K2R w - - 0 1"));
    board.makeMove(Move(Square::SQ_E2, Square::SQ_E4, MoveFlag::DOUBLE_PAWN_PUSH));
    const Key afterPush = board.key();
    EXPECT_EQ(afterPush, Zobrist::computeHash(board));
    EXPECT_EQ(board.toFen(), "4k3/8/8/8/4P3/8/8/4K2R b - e3 0 1");

    board.makeMove(Move(Square::SQ_E8, Square::SQ_D8));
    board.makeMove(Move(Square::SQ_H1, Square::SQ_H2));
    board.makeMove(Move(Square::SQ_D8, Square::SQ_E8));
    board.makeMove(Move(Square::SQ_H2, Square::SQ_H1));
    EXPECT_EQ(board.key(), afterPush);

    // With a pawn beside the pushed one the square does tell positions apart
    Board capturable, without;
    ASSERT_TRUE(capturable.setFen("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"));
    ASSERT_TRUE(without.setFen("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1"));
    EXPECT_NE(capturable.key(), without.key());
    EXPECT_EQ(capturable.key(), Zobrist::computeHash(capturable));
}

TEST(BoardTest, PutPieceReplacesTheOccupant) {
    Board board;
    board.putPiece(Piece::B_KNIGHT, Square::SQ_D1);  // Over the white queen
    EXPECT_EQ(board.pieces(Colour::WHITE, PieceType::QUEEN), 0ULL);
    EXPECT_FALSE(testBit(board.pieces(Colour::WHITE), Square::SQ_D1));
}

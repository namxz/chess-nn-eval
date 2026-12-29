#include <gtest/gtest.h>
#include <algorithm>
#include <random>
#include <vector>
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

namespace {

// The slow, obvious way: walk each ray up to the first blocker
Bitboard scanRays(int sq, Bitboard occupied, bool diagonal) {
    Bitboard attacks = 0ULL;
    for (int df = -1; df <= 1; df++) {
        for (int dr = -1; dr <= 1; dr++) {
            if ((df == 0 && dr == 0) || (df != 0 && dr != 0) != diagonal) continue;
            for (int f = sq % 8 + df, r = sq / 8 + dr; f >= 0 && f < 8 && r >= 0 && r < 8;
                 f += df, r += dr) {
                Square target = makeSquare(f, r);
                attacks |= squareBB(target);
                if (testBit(occupied, target)) break;
            }
        }
    }
    return attacks;
}

std::vector<Move> toVector(const MoveList& moves) {
    return std::vector<Move>(moves.begin(), moves.end());
}

// Reference legality: play every pseudo-legal move on a copy and look at the king
std::vector<Move> legalByCopy(const Board& board) {
    MoveList pseudo;
    generatePseudoLegalMoves(board, pseudo);

    std::vector<Move> legal;
    Colour us = board.sideToMove();
    for (Move m : pseudo) {
        Board copy = board;
        copy.makeMove(m);
        if (copy.pieces(us, PieceType::KING) && !isInCheck(copy, us)) legal.push_back(m);
    }
    return legal;
}

void expectMatchesReference(const Board& board) {
    std::vector<Move> legal = legalByCopy(board);
    MoveList moves;
    generateLegalMoves(board, moves);
    EXPECT_EQ(toVector(moves), legal) << board.toFen();

    std::vector<Move> tactical;
    for (Move m : legal) {
        if (m.isCapture() || m.isPromotion()) tactical.push_back(m);
    }
    MoveList captures;
    generateCaptures(board, captures);
    EXPECT_EQ(toVector(captures), tactical) << board.toFen();
}

}  // namespace

TEST(MoveGenTest, SlidingAttacksMatchRayScan) {
    std::mt19937_64 rng(1);
    for (int sq = 0; sq < 64; sq++) {
        Square s = static_cast<Square>(sq);
        for (int i = 0; i < 2000; i++) {
            // Alternate between dense and sparse boards
            Bitboard occ = rng();
            if (i % 2) occ &= rng() & rng();
            ASSERT_EQ(bishopAttacks(s, occ), scanRays(sq, occ, true)) << sq << ' ' << occ;
            ASSERT_EQ(rookAttacks(s, occ), scanRays(sq, occ, false)) << sq << ' ' << occ;
        }
    }
}

TEST(MoveGenTest, LegalAndCaptureListsMatchReference) {
    const char* fens[] = {
        STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "4k3/8/8/8/8/5n2/8/r3K3 w - - 0 1",        // Double check
        "4k3/8/8/8/8/3n4/1R6/r3K3 w - - 0 1",       // Double check a rook could half answer
        "8/8/8/KPp4r/8/8/8/7k w - c6 0 1",          // En passant exposes the king on the rank
        "7k/8/8/3pP3/4K3/8/8/8 w - d6 0 1",         // En passant removes the checking pawn
        "7k/b7/8/2Pp4/8/8/8/6K1 w - d6 0 1",        // En passant by a pinned pawn
        "4k3/4r3/8/8/1b6/8/3PPP2/r2QK2R w K - 0 1"  // Pins along ranks, files and diagonals
    };

    std::mt19937 rng(2);
    int positions = 0, checks = 0, doubleChecks = 0, enPassants = 0, promotions = 0;
    for (const char* fen : fens) {
        for (int game = 0; game < 8; game++) {
            Board board;
            ASSERT_TRUE(board.setFen(fen)) << fen;
            for (int ply = 0; ply < 40; ply++) {
                expectMatchesReference(board);
                MoveList moves;
                generateLegalMoves(board, moves);
                if (moves.empty()) break;

                ++positions;
                if (isInCheck(board, board.sideToMove())) {
                    ++checks;
                    Colour us = board.sideToMove();
                    Square king = lsb(board.pieces(us, PieceType::KING));
                    Bitboard occ = board.occupied();
                    int checkers = 0;
                    for (Bitboard enemies = board.pieces(flip(us)); enemies;) {
                        // Count the checkers: leave one enemy at a time, keeping the real occupancy
                        Square e = popLsb(enemies);
                        Board only = board;
                        for (Bitboard rest = board.pieces(flip(us)) & ~squareBB(e); rest;) {
                            only.removePiece(popLsb(rest));
                        }
                        if (isSquareAttacked(only, king, flip(us), occ)) ++checkers;
                    }
                    if (checkers > 1) ++doubleChecks;
                }
                for (Move m : moves) {
                    if (m.flag() == MoveFlag::EN_PASSANT) ++enPassants;
                    if (m.isPromotion()) ++promotions;
                }
                board.makeMove(moves[rng() % moves.size()]);
            }
        }
    }

    // The walk must really reach the hard cases
    EXPECT_GT(positions, 1000);
    EXPECT_GT(checks, 50);
    EXPECT_GT(doubleChecks, 0);
    EXPECT_GT(enPassants, 0);
    EXPECT_GT(promotions, 0);
}

TEST(MoveGenTest, SideWithoutKingHasNoLegalMoves) {
    Board board;
    board.removePiece(Square::SQ_E1);

    MoveList moves;
    generateLegalMoves(board, moves);
    generateCaptures(board, moves);
    EXPECT_TRUE(moves.empty());
}

TEST(MoveGenTest, StandardPositionsPerft) {
    struct Case {
        const char* fen;
        int depth;
        std::uint64_t nodes;
    };
    const Case cases[] = {
        {STARTING_FEN, 5, 4865609ULL},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
    };
    for (const Case& c : cases) {
        Board board;
        ASSERT_TRUE(board.setFen(c.fen)) << c.fen;
        EXPECT_EQ(perft(board, c.depth), c.nodes) << c.fen;
    }
}

// -----------------------------------------------------------------------------
// Checks, told without playing the move
// -----------------------------------------------------------------------------
TEST(CheckDetectorTest, AgreesWithPlayingEveryMove) {
    std::mt19937 rng(7);
    int checks = 0;
    int moves = 0;
    for (const char* fen :
         {STARTING_FEN, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
          "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "5k2/3P4/8/8/8/8/3p4/R3K2R w KQ - 0 1",
          "3k4/8/8/3pP3/8/8/8/3RK3 w - d6 0 1", "3k4/3N4/3B4/8/3R4/8/3P4/3QK3 w - - 0 1",
          "6k1/8/8/3pP3/8/1B6/8/4K3 w - d6 0 1"}) {  // En passant opens the diagonal
        for (int game = 0; game < 40; ++game) {
            Board board;
            ASSERT_TRUE(board.setFen(fen)) << fen;
            for (int ply = 0; ply < 80; ++ply) {
                MoveList legal;
                generateLegalMoves(board, legal);
                if (legal.empty()) break;
                const CheckDetector detector(board);
                for (const Move& m : legal) {
                    Board after = board;
                    after.makeMove(m);
                    const bool check = isInCheck(after, after.sideToMove());
                    ASSERT_EQ(detector.givesCheck(m), check)
                        << board.toFen() << " " << static_cast<int>(m.from()) << "-"
                        << static_cast<int>(m.to());
                    checks += check;
                    ++moves;
                }
                board.makeMove(legal[rng() % legal.size()]);
            }
        }
    }
    EXPECT_GT(checks, 5000);
    EXPECT_GT(moves, 100'000);
}

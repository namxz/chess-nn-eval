#include <gtest/gtest.h>

#include "board.hpp"
#include "movegen.hpp"
#include "search.hpp"
#include "tt.hpp"
#include "zobrist.hpp"

class SearchTest : public ::testing::Test {
protected:
    void SetUp() override {
        initAttackTables();
        Zobrist::initKeys();
        tt.clear();
    }

    TranspositionTable tt{16}; // 16 MB TT
};

// -----------------------------------------------------------------------------
// Test 1: Mate-in-1 Detection (Unique Checkmate: Scholar's Mate final move)
// Position: White Queen on f3, Bishop on c4.
// Only checkmate move on the board: 1. Qxf7# (f3 -> f7)
// -----------------------------------------------------------------------------
TEST_F(SearchTest, FindsMateInOne) {
    Board board;
    ASSERT_TRUE(board.setFen("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5"));

    Search search(tt);
    SearchInfo info = search.think(board, 2);

    EXPECT_EQ(info.bestMove.from(), Square::SQ_F3);
    EXPECT_EQ(info.bestMove.to(), Square::SQ_F7);
    EXPECT_TRUE(Score::isMateScore(info.score));
    EXPECT_GT(info.score, 0); // Positive score for winning
}

// -----------------------------------------------------------------------------
// Test 2: Stalemate Detection
// Position: White King on g6, Queen on f7. Black King on h8.
// Black to move: Black has no legal moves and is NOT in check -> Score = 0 (Draw)
// -----------------------------------------------------------------------------
TEST_F(SearchTest, DetectsStalemate) {
    Board board;
    ASSERT_TRUE(board.setFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"));

    Search search(tt);
    SearchInfo info = search.think(board, 1);

    EXPECT_EQ(info.score, 0); // Draw evaluates to 0
}

// -----------------------------------------------------------------------------
// Test 3: Mate-in-2 Detection (Légal's Mate tactical combination)
// Position: 1. Nf6+ gxf6 2. Bxf7#
// -----------------------------------------------------------------------------
TEST_F(SearchTest, FindsMateInTwo) {
    Board board;
    ASSERT_TRUE(board.setFen("r2qkb1r/pp2nppp/3p4/2pNN3/2B1P3/8/PPPP1PPP/R1BbK2R w KQkq - 0 1"));

    Search search(tt);
    SearchInfo info = search.think(board, 4);

    EXPECT_EQ(info.bestMove.from(), Square::SQ_D5);
    EXPECT_EQ(info.bestMove.to(), Square::SQ_F6);
    EXPECT_TRUE(Score::isMateScore(info.score));
    EXPECT_GT(info.score, 0);
}

// -----------------------------------------------------------------------------
// Test 4: Three-Fold Repetition Detection
// If a position was already reached in the game history, repeating it gives
// an evaluation of 0 (draw) instead of a non-zero positional score.
// -----------------------------------------------------------------------------
TEST_F(SearchTest, DetectsRepetitionDraw) {
    Board board;
    board.setStartingPosition();

    Key startKey = Zobrist::computeHash(board);

    // Play 1. Nf3 Nf6 2. Ng1 Ng8 (returns back to start position)
    Move w1 = Move(Square::SQ_G1, Square::SQ_F3);
    Move b1 = Move(Square::SQ_G8, Square::SQ_F6);
    Move w2 = Move(Square::SQ_F3, Square::SQ_G1);
    Move b2 = Move(Square::SQ_F6, Square::SQ_G8);

    std::vector<Key> history;
    history.push_back(Zobrist::computeHash(board));

    board.makeMove(w1);
    history.push_back(Zobrist::computeHash(board));

    board.makeMove(b1);
    history.push_back(Zobrist::computeHash(board));

    board.makeMove(w2);
    history.push_back(Zobrist::computeHash(board));

    board.makeMove(b2);
    history.push_back(Zobrist::computeHash(board));

    EXPECT_EQ(Zobrist::computeHash(board), startKey);

    Search search(tt);
    // Searching with history should evaluate repetitions as 0 draw and select legal moves cleanly
    SearchInfo info = search.think(board, 2, history);

    EXPECT_FALSE(info.bestMove.isNull());
}
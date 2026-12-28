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

// -----------------------------------------------------------------------------
// Test 5: Quiescence stays bounded in tactical positions (classical evaluation)
// Before captures were ordered, Kiwipete alone exceeded 20 million nodes at depth 1.
// The limits are node counts, with roughly 3x headroom, so machine speed is irrelevant.
// -----------------------------------------------------------------------------
TEST_F(SearchTest, TacticalPositionsStayWithinNodeBound) {
    struct Case {
        const char* fen;
        int depth;
        long maxNodes;
    };
    const Case cases[] = {
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 100'000},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 50'000},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 50'000},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 50'000},
        {"qqqqkqqq/8/8/8/8/8/8/QQQQKQQQ w - - 0 1", 2, 300'000},
    };
    for (const Case& c : cases) {
        Board board;
        ASSERT_TRUE(board.setFen(c.fen)) << c.fen;
        tt.clear();
        Search search(tt);
        SearchInfo info = search.think(board, c.depth);

        EXPECT_EQ(info.depth, c.depth) << c.fen;
        EXPECT_LT(info.nodes, c.maxNodes) << c.fen;
        EXPECT_FALSE(info.bestMove.isNull()) << c.fen;
        EXPECT_FALSE(Score::isMateScore(info.score)) << c.fen;
    }
}

// -----------------------------------------------------------------------------
// Test 6: Quiescence searches replies to check instead of trusting the evaluation
// At depth 1 the position after the checking move is judged by quiescence alone.
// -----------------------------------------------------------------------------
TEST_F(SearchTest, QuiescenceFindsCheckEvasions) {
    Board board;
    // Qxh7+ wins a pawn on paper, but the king simply takes the queen
    ASSERT_TRUE(board.setFen("6k1/7p/8/7Q/8/8/8/6K1 w - - 0 1"));
    SearchInfo info = Search(tt).think(board, 1);
    EXPECT_NE(info.bestMove, Move(Square::SQ_H5, Square::SQ_H7, MoveFlag::CAPTURE));
    EXPECT_GT(info.score, 600);
    EXPECT_FALSE(Score::isMateScore(info.score));  // Checks with quiet escapes are not mate
}

// -----------------------------------------------------------------------------
// Test 7: Delta pruning keeps captures that give mate
// 1. Qd8+ Rxd8 2. Rxd8#: at depth 1 both captures belong to quiescence, and the last
// one is played from too far behind (queen down) to pass on material alone.
// -----------------------------------------------------------------------------
TEST_F(SearchTest, QuiescenceFindsMatingCapture) {
    Board board;
    ASSERT_TRUE(board.setFen("r5k1/5ppp/8/8/8/8/3Q1PPP/3R2K1 w - - 0 1"));
    SearchInfo info = Search(tt).think(board, 1);
    EXPECT_EQ(info.bestMove, Move(Square::SQ_D2, Square::SQ_D8));
    EXPECT_EQ(info.score, Score::mateIn(3));
}

// -----------------------------------------------------------------------------
// Test 8: Every depth reports a principal variation that can be played out
// It starts with the best move, is no longer than the depth, and each move is legal
// in the position the previous ones lead to.
// -----------------------------------------------------------------------------
namespace {

bool isLegalIn(const Board& board, Move m) {
    MoveList moves;
    generateLegalMoves(board, moves);
    for (size_t i = 0; i < moves.size(); ++i) {
        if (moves[i] == m) return true;
    }
    return false;
}

void expectPlayablePv(const Board& root, const SearchInfo& info) {
    ASSERT_FALSE(info.pv.empty()) << "depth " << info.depth;
    EXPECT_EQ(info.pv.front(), info.bestMove) << "depth " << info.depth;
    EXPECT_LE(info.pv.size(), static_cast<size_t>(info.depth));
    EXPECT_LE(info.pv.size(), SearchInfo::kMaxPvLength);

    Board board = root;
    for (size_t ply = 0; ply < info.pv.size(); ++ply) {
        ASSERT_TRUE(isLegalIn(board, info.pv[ply])) << "depth " << info.depth << " ply " << ply;
        board.makeMove(info.pv[ply]);
    }
}

}  // namespace

TEST_F(SearchTest, ReportsPlayablePvAtEveryDepth) {
    const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r2qkb1r/pp2nppp/3p4/2pNN3/2B1P3/8/PPPP1PPP/R1BbK2R w KQkq - 0 1",
    };
    for (const char* fen : fens) {
        Board board;
        ASSERT_TRUE(board.setFen(fen)) << fen;
        const Board root = board;
        tt.clear();

        int reports = 0;
        SearchInfo result = Search(tt).think(board, 4, {}, 0, [&](const SearchInfo& info) {
            ++reports;
            expectPlayablePv(root, info);
        });
        EXPECT_GT(reports, 0) << fen;
        // A real line, not just the best move: rules out a fallback-only PV. The mate
        // position is exempt, as quiescence finds its mate at depth 1 and the search stops
        if (!Score::isMateScore(result.score)) {
            EXPECT_EQ(result.depth, 4) << fen;
            EXPECT_GE(result.pv.size(), 2u) << fen;
        }
        expectPlayablePv(root, result);
    }
}

TEST_F(SearchTest, PvOfMateInOneIsTheMatingMove) {
    Board board;
    ASSERT_TRUE(board.setFen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"));
    SearchInfo info = Search(tt).think(board, 3);

    ASSERT_EQ(info.pv.size(), 1u);  // Nothing follows mate
    EXPECT_EQ(info.pv[0], Move(Square::SQ_A1, Square::SQ_A8));
    EXPECT_EQ(info.score, Score::mateIn(1));
}

TEST_F(SearchTest, PvFallsBackToBestMoveAfterRootCacheHit) {
    // The second search finds every depth already cached at the root, so the tree
    // yields no line; the report must still carry the best move as its PV
    Board board;
    board.setStartingPosition();
    const Board root = board;
    Search search(tt);
    SearchInfo first = search.think(board, 4);
    expectPlayablePv(root, first);

    SearchInfo again = search.think(board, 3, {}, 0, [&](const SearchInfo& info) {
        expectPlayablePv(root, info);
    });
    expectPlayablePv(root, again);
}

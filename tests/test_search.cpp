#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <type_traits>

#include "bench.hpp"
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

// -----------------------------------------------------------------------------
// Time limits
// The clock is checked by node count, so an overslept callback makes the next depth
// run out of time whatever the speed of the machine.
// -----------------------------------------------------------------------------
namespace {

constexpr const char* kKiwipete =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

}  // namespace

TEST_F(SearchTest, HardLimitAbandonsTheRunningDepth) {
    Board board;
    ASSERT_TRUE(board.setFen(kKiwipete));
    const std::string before = board.toFen();

    // Use up the time once a depth is so large that the next one must read the clock,
    // which happens every 2048 nodes
    int reports = 0;
    int slowDepth = 0;
    SearchInfo last;
    Search search(tt);
    SearchInfo info = search.think(board, SearchLimits{20, 0, 200}, {}, [&](const SearchInfo& r) {
        ++reports;
        last = r;
        if (slowDepth == 0 && r.nodes > 4096) {
            slowDepth = r.depth;
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    });

    ASSERT_GT(slowDepth, 0);
    EXPECT_EQ(reports, slowDepth);
    EXPECT_EQ(info.depth, slowDepth);
    EXPECT_EQ(info.bestMove, last.bestMove);
    EXPECT_EQ(info.score, last.score);
    EXPECT_EQ(info.pv, last.pv);
    EXPECT_GT(info.nodes, last.nodes);  // The abandoned work is still counted
    EXPECT_LE(info.nodes - last.nodes, 2048);
    EXPECT_EQ(board.toFen(), before);

    TTEntry entry;  // The abandoned root left the cache alone
    ASSERT_TRUE(tt.probe(Zobrist::computeHash(board), entry));
    EXPECT_EQ(entry.depth, slowDepth);
}

// Every queen can take several others, so depth 1 alone takes millions of nodes
constexpr const char* kQueens = "qqqqkqqq/qqqqqqqq/8/8/8/8/QQQQQQQQ/QQQQKQQQ w - - 0 1";

TEST_F(SearchTest, HardLimitAlsoStopsDepthOne) {
    Board board;
    ASSERT_TRUE(board.setFen(kQueens));
    const Board root = board;

    int reports = 0;
    SearchInfo info = Search(tt).think(board, SearchLimits{64, 0, 1}, {},
                                       [&](const SearchInfo&) { ++reports; });
    EXPECT_EQ(info.depth, 0);  // Nothing was completed
    EXPECT_EQ(reports, 1);     // The move is still reported
    EXPECT_LT(info.nodes, 1'000'000);
    EXPECT_EQ(info.pv, std::vector<Move>{info.bestMove});
    EXPECT_TRUE(isLegalIn(root, info.bestMove));
}

TEST_F(SearchTest, LimitsWaitWhilePondering) {
    Board board;
    std::atomic<bool> ponder{true};
    SearchLimits limits{8, 1, 1, 1};
    limits.ponder = &ponder;
    EXPECT_EQ(Search(tt).think(board, limits).depth, 8);

    // From the moment the move is played, they count again
    tt.clear();
    const SearchInfo info = Search(tt).think(board, limits, {}, [&](const SearchInfo& i) {
        if (i.depth == 3) ponder = false;
    });
    EXPECT_EQ(info.depth, 3);
}

TEST_F(SearchTest, AStopSetBeforehandStillGivesAMove) {
    Board board;
    const std::atomic<bool> stop{true};
    SearchLimits limits{30, 0, 0};
    limits.stop = &stop;
    const SearchInfo info = Search(tt).think(board, limits);
    EXPECT_EQ(info.depth, 1);
    EXPECT_FALSE(info.bestMove.isNull());
}

TEST_F(SearchTest, NodeLimitIsExactAndAlwaysGivesAMove) {
    Board board;
    ASSERT_TRUE(board.setFen(kKiwipete));
    const Board root = board;

    for (long long limit : {1LL, 100LL, 5000LL}) {
        tt.clear();
        int reports = 0;
        SearchInfo info = Search(tt).think(board, SearchLimits{64, 0, 0, limit}, {},
                                           [&](const SearchInfo&) { ++reports; });
        EXPECT_EQ(info.nodes, limit);
        EXPECT_GE(reports, 1) << limit;
        ASSERT_FALSE(info.pv.empty()) << limit;
        EXPECT_EQ(info.pv.front(), info.bestMove) << limit;
        EXPECT_TRUE(isLegalIn(root, info.bestMove)) << limit;

        tt.clear();
        SearchInfo again = Search(tt).think(board, SearchLimits{64, 0, 0, limit});
        EXPECT_EQ(again.bestMove, info.bestMove) << limit;
        EXPECT_EQ(again.score, info.score) << limit;
    }

    // Limits that stop a reduced search, which must not be followed by the full one
    ASSERT_TRUE(board.setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));
    for (long long limit = 1785; limit < 1800; ++limit) {
        tt.clear();
        EXPECT_EQ(Search(tt).think(board, SearchLimits{64, 0, 0, limit}).nodes, limit);
    }
}

TEST_F(SearchTest, StoppedDepthOneStillSeesAFinishedGame) {
    Board board;
    ASSERT_TRUE(board.setFen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"));  // Mated
    EXPECT_EQ(Search(tt).think(board, SearchLimits{64, 0, 0, 1}).score, Score::matedIn(0));
    ASSERT_TRUE(board.setFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"));  // Stalemated
    EXPECT_EQ(Search(tt).think(board, SearchLimits{64, 0, 0, 1}).score, 0);
}

TEST_F(SearchTest, SingleTimeBudgetGivesSoftAndHardLimits) {
    SearchLimits limits = SearchLimits::timeLimited(6, 1000);
    EXPECT_EQ(limits.softMs, 500);
    EXPECT_EQ(limits.hardMs, 1000);
    EXPECT_EQ(SearchLimits::timeLimited(6, 1).softMs, 1);  // 0 would mean no limit
    EXPECT_EQ(SearchLimits::timeLimited(6, -5).hardMs, 0);
}

// -----------------------------------------------------------------------------
// Mate distances survive a transposition
// Black's only move leads to a position where White mates in one.
// -----------------------------------------------------------------------------
TEST_F(SearchTest, CachedMateDistanceIsRelativeToTheNode) {
    Board root;
    ASSERT_TRUE(root.setFen("7k/R7/8/8/8/8/8/1R5K b - - 0 1"));
    Board child = root;
    child.makeMove(Move(Square::SQ_H8, Square::SQ_G8));

    // Stored one ply down, read at the root
    Search search(tt);
    Board board = root;
    ASSERT_EQ(search.think(board, 4).score, Score::matedIn(2));
    board = child;
    EXPECT_EQ(search.think(board, 2).score, Score::mateIn(1));

    // Stored at the root, read one ply down
    tt.clear();
    Search fresh(tt);
    board = child;
    ASSERT_EQ(fresh.think(board, 3).score, Score::mateIn(1));
    board = root;
    EXPECT_EQ(fresh.think(board, 2).score, Score::matedIn(2));
}

// -----------------------------------------------------------------------------
// Move ordering statistics
// -----------------------------------------------------------------------------
TEST_F(SearchTest, HistoryStaysBelowKillerScores) {
    int entry = 0;
    for (int i = 0; i < 100'000; ++i) entry = Search::updatedHistory(entry, 400);
    EXPECT_LE(entry, Search::kMaxHistory);
    EXPECT_GT(entry, Search::kMaxHistory / 2);
    EXPECT_LE(Search::updatedHistory(0, 1'000'000), Search::kMaxHistory);
    EXPECT_LT(Search::kMaxHistory, 800'000);  // The second killer's score
}

TEST_F(SearchTest, NewSearchFadesHistoryAndClearsKillers) {
    Board board;
    Search search(tt);
    search.think(board, 5);

    auto sumHistory = [&] {
        long long sum = 0;
        for (Colour c : {Colour::WHITE, Colour::BLACK}) {
            for (int from = 0; from < 64; ++from) {
                for (int to = 0; to < 64; ++to) {
                    sum += search.historyScore(c, static_cast<Square>(from),
                                               static_cast<Square>(to));
                }
            }
        }
        return sum;
    };
    const long long before = sumHistory();
    ASSERT_GT(before, 0);
    ASSERT_FALSE(search.killerMove(1, 0).isNull());

    search.think(board, 0);  // Searches nothing: only the preparation runs
    EXPECT_LE(sumHistory(), before / 2);
    EXPECT_GT(sumHistory(), 0);
    EXPECT_TRUE(search.killerMove(1, 0).isNull());
}

// -----------------------------------------------------------------------------
// 50-move rule
// -----------------------------------------------------------------------------
TEST_F(SearchTest, FiftyMoveRuleDrawsAtEveryDepth) {
    Board board;
    // A queen up, but every move is quiet and completes the 50 moves
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/8/Q3K3 w - - 99 80"));
    for (int depth : {1, 3}) {
        tt.clear();
        EXPECT_EQ(Search(tt).think(board, depth).score, 0) << depth;
    }
}

TEST_F(SearchTest, MateOutranksTheFiftyMoveRule) {
    Board board;
    ASSERT_TRUE(board.setFen("k7/8/1K6/8/8/8/8/7R w - - 99 80"));
    for (int depth : {1, 3}) {
        tt.clear();
        EXPECT_EQ(Search(tt).think(board, depth).score, Score::mateIn(1)) << depth;
    }
}

TEST_F(SearchTest, FiftyMoveDrawIgnoresCachedScores) {
    Board board;
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/8/Q3K3 w - - 99 80"));
    MoveList moves;
    generateLegalMoves(board, moves);
    for (const Move& m : moves) {  // As if each child had been searched with a fresh clock
        Board child = board;
        child.makeMove(m);
        tt.store(Zobrist::computeHash(child), Move{}, -900, 10, TTFlag::EXACT);
    }
    EXPECT_EQ(Search(tt).think(board, 2).score, 0);
}

// -----------------------------------------------------------------------------
// Dead positions
// -----------------------------------------------------------------------------
TEST_F(SearchTest, DeadPositionScoresAsDraw) {
    Board board;
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1"));
    EXPECT_EQ(Search(tt).think(board, 3).score, 0);

    // Winning the rook leaves K+B against K, reached only in quiescence
    tt.clear();
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/1r6/B3K3 w - - 0 1"));
    EXPECT_EQ(Search(tt).think(board, 1).score, 0);
}

// -----------------------------------------------------------------------------
// Null move pruning never passes twice in a row
// -----------------------------------------------------------------------------
TEST_F(SearchTest, NeverPlaysTwoNullMovesInARow) {
    Board board;  // Two nulls need depth 8 below the root
    ASSERT_TRUE(board.setFen("4k3/8/8/3r4/3R4/8/8/4K3 w - - 0 1"));
    Search search(tt);
    search.think(board, 9);
    EXPECT_EQ(search.longestNullRun(), 1);
}

TEST_F(SearchTest, NodeCountIs64Bit) {
    static_assert(std::is_same_v<decltype(SearchInfo::nodes), long long>);
}

// -----------------------------------------------------------------------------
// Cached scores must not hide what the key leaves out: history and the 50-move clock
// -----------------------------------------------------------------------------
namespace {

// The keys of every position one root move away, each twice so that one of the two is
// an even number of plies back, and then the root
std::vector<Key> historyOfChildren(const Board& root, bool passed = false) {
    std::vector<Key> history;
    MoveList moves;
    generateLegalMoves(root, moves);
    for (const Move& m : moves) {
        Board child = root;
        child.makeMove(m);
        if (passed) child.flipSideToMove();
        history.insert(history.end(), 2, child.key());
    }
    history.push_back(root.key());
    return history;
}

}  // namespace

TEST_F(SearchTest, RootCacheHitDoesNotIgnoreTheHistory) {
    Board board;
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"));
    Search search(tt);
    const Move cached = search.think(board, 6).bestMove;

    // Play it, then both sides go back: playing it again would repeat a position
    std::vector<Key> history{board.key()};
    Board line = board;
    line.makeMove(cached);
    history.push_back(line.key());
    MoveList replies;
    generateLegalMoves(line, replies);
    const Move back(cached.to(), cached.from());
    for (const Move& reply : replies) {
        Board next = line;
        next.makeMove(reply);
        MoveList ours;
        generateLegalMoves(next, ours);
        if (std::find(ours.begin(), ours.end(), back) == ours.end()) continue;
        next.makeMove(back);
        const Move undo(reply.to(), reply.from());
        MoveList theirs;
        generateLegalMoves(next, theirs);
        if (std::find(theirs.begin(), theirs.end(), undo) == theirs.end()) continue;
        history.push_back((line.makeMove(reply), line.key()));
        history.push_back((line.makeMove(back), line.key()));
        line.makeMove(undo);
        history.push_back(line.key());
        break;
    }
    ASSERT_EQ(history.size(), 5u);
    ASSERT_EQ(history.back(), history.front());

    SearchInfo info = search.think(line, 6, history);
    EXPECT_FALSE(info.bestMove.isNull());
    EXPECT_NE(info.bestMove, cached);
    EXPECT_GT(info.score, 300);
}

TEST_F(SearchTest, CacheFromAFreshClockDoesNotHideTheFiftyMoveRule) {
    Board fresh;
    ASSERT_TRUE(fresh.setFen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"));
    Board late;
    ASSERT_TRUE(late.setFen("4k3/8/8/8/8/8/8/Q3K3 w - - 98 80"));
    const int cold = Search(tt).think(late, 4).score;
    ASSERT_EQ(cold, 0);

    tt.clear();
    Search search(tt);
    MoveList moves;
    generateLegalMoves(fresh, moves);
    for (const Move& m : moves) {
        Board child = fresh;
        child.makeMove(m);
        search.think(child, 6);
    }
    EXPECT_EQ(search.think(late, 4).score, cold);
}

TEST_F(SearchTest, RepetitionAtTheLastPlyIsADraw) {
    Board board;
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/8/R3K3 w - - 60 80"));
    EXPECT_EQ(Search(tt).think(board, 1, historyOfChildren(board)).score, 0);
}

TEST_F(SearchTest, RepetitionReachesNoFurtherThanTheHalfmoveClock) {
    Board board;  // A clock of 0: no earlier position can be reached again
    ASSERT_TRUE(board.setFen("4k3/8/8/8/8/8/8/R3K3 w - - 0 80"));
    EXPECT_GT(Search(tt).think(board, 1, historyOfChildren(board)).score, 300);
}

TEST_F(SearchTest, NullMoveBarsRepetitionOfEarlierPositions) {
    // With knights and every king move a parity apart, "a knight moved and it is still
    // White's turn" is reachable only by passing. Such keys in the history must not count
    Board board;
    ASSERT_TRUE(board.setFen("1n2k1n1/8/8/8/8/8/8/1N2K1N1 w - - 20 40"));
    const std::vector<Key> passed = historyOfChildren(board, true);
    const long long plain = Search(tt).think(board, 5).nodes;
    tt.clear();
    EXPECT_EQ(Search(tt).think(board, 5, passed).nodes, plain);
}

// -----------------------------------------------------------------------------
// Quiescence sees stalemate
// -----------------------------------------------------------------------------
TEST_F(SearchTest, DoesNotStalemateAWonPositionAtDepthOne) {
    Board board;
    ASSERT_TRUE(board.setFen("8/2Q5/8/8/8/8/4K3/7k w - - 0 1"));
    SearchInfo info = Search(tt).think(board, 1);
    EXPECT_GT(info.score, 500);

    board.makeMove(info.bestMove);
    MoveList moves;
    generateLegalMoves(board, moves);
    EXPECT_TRUE(!moves.empty() || isInCheck(board, board.sideToMove()));
}

// -----------------------------------------------------------------------------
// En passant and promotions are not quiet moves
// -----------------------------------------------------------------------------
TEST_F(SearchTest, KillersAreQuietMoves) {
    for (const char* fen : {"4k3/P6P/8/8/8/8/p6p/4K3 w - - 0 1",
                            "4k3/1p1p1p1p/8/P1P1P1P1/1p1p1p1p/8/P1P1P1P1/4K3 w - - 0 1"}) {
        Board board;
        ASSERT_TRUE(board.setFen(fen)) << fen;
        tt.clear();
        Search search(tt);
        search.think(board, 7);
        for (int ply = 0; ply < 64; ++ply) {
            for (int slot = 0; slot < 2; ++slot) {
                const Move killer = search.killerMove(ply, slot);
                EXPECT_FALSE(killer.isCapture()) << fen << " ply " << ply;
                EXPECT_FALSE(killer.isPromotion()) << fen << " ply " << ply;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Zero windows, re-searches and aspiration windows leave a sound result
// -----------------------------------------------------------------------------
TEST_F(SearchTest, PvAndScoreStaySoundOverManyPositions) {
    for (const char* fen : kBenchPositions) {
        Board board;
        ASSERT_TRUE(board.setFen(fen)) << fen;
        const Board root = board;
        tt.clear();
        const SearchInfo result = Search(tt).think(board, 7, {}, 0, [&](const SearchInfo& info) {
            expectPlayablePv(root, info);
            EXPECT_LE(std::abs(info.score), Score::MATE) << fen << " depth " << info.depth;
        });
        EXPECT_GT(result.depth, 0) << fen;
    }
}

// Both sides are played by the search, which has to mate before the fifty-move rule
TEST_F(SearchTest, MatesABareKingWithMinorPieces) {
    for (const char* fen : {"8/8/8/3k4/8/8/8/2B1KB2 w - - 0 1", "8/8/8/3k4/8/8/8/1NB1K3 w - - 0 1",
                            "4k1n1/5b2/8/8/3K4/8/8/8 b - - 0 1"}) {
        Board board;
        ASSERT_TRUE(board.setFen(fen)) << fen;
        tt.clear();
        Search search(tt);
        std::vector<Key> played;
        MoveList moves;
        generateLegalMoves(board, moves);
        while (!moves.empty() && board.halfmoveClock() < 100) {
            played.push_back(board.key());
            const SearchInfo info = search.think(board, SearchLimits{64, 0, 0, 30'000}, played);
            ASSERT_FALSE(info.bestMove.isNull()) << fen;
            board.makeMove(info.bestMove);
            moves.clear();
            generateLegalMoves(board, moves);
        }
        EXPECT_TRUE(moves.empty() && isInCheck(board, board.sideToMove()))
            << fen << " drawn after " << board.halfmoveClock() << " plies";
    }
}

// However far behind, a bare king that takes the last piece has drawn. In a zero window
// around that score, a capture skipped as hopeless would show as a fail low
TEST_F(SearchTest, ABareKingSeesThatTakingTheLastPieceDraws) {
    for (const char* fen : {"8/8/8/8/4R3/3k4/8/7K b - - 0 1", "8/8/8/8/4Q3/8/3k4/7K b - - 0 1",
                            "7k/8/3K4/4r3/8/8/8/8 w - - 0 1"}) {
        Board board;
        ASSERT_TRUE(board.setFen(fen));
        MoveList captures;
        generateCaptures(board, captures);
        tt.clear();
        EXPECT_EQ(Search(tt).quiescence(board, -1, 0) >= 0, !captures.empty()) << fen;
    }
}

// Taking the last piece is worth far more than the piece, as the endgame is then won
TEST_F(SearchTest, SeesThatTakingTheLastPieceWins) {
    Board board;
    ASSERT_TRUE(board.setFen("r7/7k/8/8/8/8/8/Q6K w - - 0 1"));
    EXPECT_GT(Search(tt).quiescence(board, 1500, 1501), 1500);
}

TEST_F(SearchTest, NeverLeavesTheLastPieceToABareKing) {
    int searched = 0;
    for (int rook = 0; rook < 64; rook += 3) {
        for (int king = 0; king < 64; ++king) {
            constexpr int kOwnKing = static_cast<int>(Square::SQ_E1);
            if (rook == king || rook == kOwnKing || king == kOwnKing) continue;
            Board placed;
            ASSERT_TRUE(placed.setFen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
            placed.removePiece(Square::SQ_E8);
            placed.putPiece(Piece::W_ROOK, static_cast<Square>(rook));
            placed.putPiece(Piece::B_KING, static_cast<Square>(king));
            Board board;
            if (!board.setFen(placed.toFen())) continue;  // Kings side by side
            if (isInCheck(board, Colour::BLACK)) continue;  // White to move: not legal
            if (isSquareAttacked(board, static_cast<Square>(rook), Colour::BLACK)) continue;

            tt.clear();
            const SearchInfo info = Search(tt).think(board, 1);
            board.makeMove(info.bestMove);
            MoveList captures;
            generateCaptures(board, captures);
            EXPECT_TRUE(captures.empty()) << board.toFen();
            ++searched;
        }
    }
    EXPECT_GT(searched, 500);
}

TEST_F(SearchTest, PromotesToAQueenAgainstABareKing) {
    for (const char* fen : {"8/P6k/8/8/8/8/1K6/2B5 w - - 0 1", "7k/P7/8/8/8/8/1K6/2B5 w - - 0 1"}) {
        Board board;
        ASSERT_TRUE(board.setFen(fen)) << fen;
        tt.clear();
        EXPECT_EQ(Search(tt).think(board, 6).bestMove.flag(), MoveFlag::PROMOTION_QUEEN) << fen;
    }
}

// Each distance was verified by exhaustive search
TEST_F(SearchTest, FindsShortestMatesWithinReasonableDepth) {
    struct Case {
        const char* fen;
        int moves;
    };
    const Case cases[] = {
        {"7k/8/5K2/8/8/8/8/6R1 w - - 0 1", 2},
        {"r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w KQ - 0 1", 2},
        {"k7/8/2K5/8/8/8/8/7R w - - 0 1", 2},
        {"r1b3kr/ppp1Bp1p/1b6/n2P4/2p3q1/2Q2N2/P4PPP/RN2R1K1 w - - 1 1", 3},
        {"r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", 3},
        {"2k5/8/8/3K4/8/8/8/7R w - - 0 1", 3},
        {"r1bqr3/ppp1B1kp/1b4p1/n2B4/3PQ1P1/2P5/P4P2/RN4K1 w - - 1 1", 4},
        {"2k4r/1r1q2pp/QBp2p2/1p6/8/8/P4PPP/2R3K1 w - - 1 1", 4},
        {"5k2/8/8/8/3K4/8/8/Q7 w - - 0 1", 4},
    };
    for (const Case& c : cases) {
        Board board;
        ASSERT_TRUE(board.setFen(c.fen)) << c.fen;
        tt.clear();
        const SearchInfo info = Search(tt).think(board, 2 * c.moves + 5);
        EXPECT_EQ(info.score, Score::mateIn(2 * c.moves - 1)) << c.fen;
    }
}

// -----------------------------------------------------------------------------
// Correction history
// -----------------------------------------------------------------------------
TEST_F(SearchTest, CorrectionStaysWithinItsLimit) {
    Board board;
    ASSERT_TRUE(board.setFen(kKiwipete));
    CorrectionHistory corrections;
    for (int sign : {1, -1}) {
        for (int i = 0; i < 5000; ++i) {
            corrections.update(board, sign * (i % 5 == 0 ? Score::MATE : 500), i % 40);
            ASSERT_LE(std::abs(corrections.correction(board)), CorrectionHistory::kMaxCorrection);
        }
        EXPECT_EQ(corrections.correction(board), sign * CorrectionHistory::kMaxCorrection);
    }
    corrections.clear();
    EXPECT_EQ(corrections.correction(board), 0);
}

// Each of the three parts counts a third, and what was learned with White to move says
// nothing with Black to move
TEST_F(SearchTest, CorrectionFollowsPawnsAndThePiecesOfEachColour) {
    CorrectionHistory corrections;
    Board board;
    ASSERT_TRUE(board.setFen("1n2k3/pp6/8/8/8/8/PP6/4K2R w - - 0 1"));
    for (int i = 0; i < 1000; ++i) corrections.update(board, 500, 10);
    constexpr int kAll = CorrectionHistory::kMaxCorrection;
    struct Case {
        const char* fen;
        int parts;
    };
    for (const Case& c : {Case{"1n2k3/pp6/8/8/8/8/PP6/4K2R w - - 0 1", 3},
                          Case{"1n2k3/p1p5/8/8/8/8/PP6/4K2R w - - 0 1", 2},    // Pawns
                          Case{"1n2k3/pp6/8/8/8/8/PP6/4K1R1 w - - 0 1", 2},    // White's rook
                          Case{"4k1n1/pp6/8/8/8/8/PP6/4K2R w - - 0 1", 2},     // Black's knight
                          Case{"4k1n1/1pp5/8/8/8/8/PP6/4K1R1 w - - 0 1", 0},   // All of them
                          Case{"1n2k3/pp6/8/8/8/8/PP6/4K2R b - - 0 1", 0}}) {  // Black to move
        Board other;
        ASSERT_TRUE(other.setFen(c.fen));
        EXPECT_EQ(corrections.correction(other), kAll * c.parts / 3) << c.fen;
    }
}

TEST_F(SearchTest, LearnsOnlyWhereTheScoreShowsTheEvaluationToBeOff) {
    const Move quiet(Square::SQ_E2, Square::SQ_E4);
    const Move capture(Square::SQ_E4, Square::SQ_D5, MoveFlag::CAPTURE);
    EXPECT_TRUE(Search::showsCorrection(20, 50, TTFlag::EXACT, quiet));
    EXPECT_TRUE(Search::showsCorrection(20, 50, TTFlag::LOWERBOUND, quiet));
    EXPECT_FALSE(Search::showsCorrection(20, 10, TTFlag::LOWERBOUND, quiet));
    EXPECT_TRUE(Search::showsCorrection(20, 10, TTFlag::UPPERBOUND, quiet));
    EXPECT_FALSE(Search::showsCorrection(20, 50, TTFlag::UPPERBOUND, quiet));
    EXPECT_FALSE(Search::showsCorrection(20, 50, TTFlag::EXACT, capture));
    EXPECT_FALSE(Search::showsCorrection(20, 50, TTFlag::LOWERBOUND, capture));
    EXPECT_TRUE(Search::showsCorrection(20, 10, TTFlag::UPPERBOUND, capture));
    EXPECT_FALSE(Search::showsCorrection(20, Score::mateIn(5), TTFlag::EXACT, quiet));
}

// Pruning and quiescence go by the corrected evaluation, the cache keeps the plain one
TEST_F(SearchTest, SearchLearnsCorrectionsUsesThemAndForgetsThem) {
    Search search(tt);
    int atRoot = 0;
    int below = 0;
    std::vector<Board> boards;
    for (const char* fen : kBenchPositions) {
        Board board;
        ASSERT_TRUE(board.setFen(fen)) << fen;
        const Move best = search.think(board, 7).bestMove;
        const int correction = search.correctionOf(board);
        Board child = board;
        child.makeMove(best);
        atRoot += correction != 0;
        below += search.correctionOf(child) != 0;
        boards.push_back(board);
        if (isInCheck(board, board.sideToMove())) continue;

        TTEntry entry;
        ASSERT_TRUE(tt.probe(board.key(), entry)) << fen;
        EXPECT_EQ(entry.eval, search.staticEvaluation(board)) << fen;
        MoveList captures;
        generateCaptures(board, captures);
        if (!captures.empty()) continue;
        tt.clear();
        EXPECT_EQ(search.quiescence(board, -Score::INF, Score::INF),
                  search.staticEvaluation(board) + correction) << fen;
    }
    EXPECT_GT(atRoot, 0);
    EXPECT_GT(below, 0);
    search.clear();
    for (const Board& board : boards) EXPECT_EQ(search.correctionOf(board), 0);
}

// Small differences drive a bare king into the right corner. They are neither corrected
// nor learned from, as positions with more pieces share the entries
TEST_F(SearchTest, LeavesWonEndgamesOutOfTheCorrection) {
    Search search(tt);
    Board won;
    ASSERT_TRUE(won.setFen("8/8/3k4/8/8/2Q1K3/8/8 w - - 0 1"));
    search.think(won, 10);
    EXPECT_EQ(search.correctionOf(won), 0);
    Board open;
    ASSERT_TRUE(open.setFen("8/5r2/3k4/8/8/2Q1K3/8/8 w - - 0 1"));
    EXPECT_EQ(search.correctionOf(open), 0);

    search.think(open, 8);  // Fills the entries for the pawns and for White's pieces
    EXPECT_NE(search.correctionOf(open), 0);
    EXPECT_EQ(search.correctionOf(won), 0);
}

// -----------------------------------------------------------------------------
// Quiet moves tried in vain before a cut-off lose history
// -----------------------------------------------------------------------------
TEST_F(SearchTest, HistoryMalusStaysWithinItsBound) {
    int entry = 0;
    for (int i = 0; i < 100'000; ++i) entry = Search::updatedHistory(entry, -400);
    EXPECT_GE(entry, -Search::kMaxHistory);
    EXPECT_LT(entry, -Search::kMaxHistory / 2);
    EXPECT_GE(Search::updatedHistory(0, -1'000'000), -Search::kMaxHistory);
}

TEST_F(SearchTest, QuietMovesSearchedInVainLoseHistory) {
    Board board;
    ASSERT_TRUE(board.setFen(kKiwipete));
    Search search(tt);
    search.think(board, 8);

    int negative = 0;
    int positive = 0;
    for (Colour c : {Colour::WHITE, Colour::BLACK}) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                const int score = search.historyScore(c, static_cast<Square>(from),
                                                      static_cast<Square>(to));
                negative += score < 0;
                positive += score > 0;
            }
        }
    }
    EXPECT_GT(negative, 0);
    EXPECT_GT(positive, 0);
}

// -----------------------------------------------------------------------------
// Zugzwang: in pawn endings the right to pass would change the result
// -----------------------------------------------------------------------------
TEST_F(SearchTest, PawnEndingsKeepTheirResultDespiteZugzwang) {
    struct Case {
        const char* fen;
        int lowest, highest;  // For the side to move
    };
    const Case cases[] = {
        // Black must give way and the pawn queens
        {"4k3/8/4K3/4P3/8/8/8/8 b - - 0 1", -Score::MATE, -500},
        {"8/4k3/8/4K3/4P3/8/8/8 b - - 0 1", -Score::MATE, -500},
        // With White to move instead, Black keeps the opposition and draws
        {"8/4k3/8/4K3/4P3/8/8/8 w - - 0 1", -50, 300},
        // Trebuchet: whoever moves loses the pawn and the game
        {"8/8/8/2Kp4/3Pk3/8/8/8 w - - 0 1", -Score::MATE, -500},
    };
    for (const Case& c : cases) {
        Board board;
        ASSERT_TRUE(board.setFen(c.fen)) << c.fen;
        tt.clear();
        const SearchInfo info = Search(tt).think(board, 18);
        EXPECT_GE(info.score, c.lowest) << c.fen;
        EXPECT_LE(info.score, c.highest) << c.fen;
    }
}

// -----------------------------------------------------------------------------
// Quiescence uses the transposition table
// -----------------------------------------------------------------------------
TEST_F(SearchTest, QuiescenceCachesItsResultsAtDepthZero) {
    Board board;
    board.setStartingPosition();
    Search(tt).think(board, 1);
    board.makeMove(Move(Square::SQ_B1, Square::SQ_C3));
    TTEntry entry;
    ASSERT_TRUE(tt.probe(board.key(), entry));
    EXPECT_EQ(entry.depth, 0);
}

TEST_F(SearchTest, QuiescenceEntriesDoNotEvictSearches) {
    const Key first = 1;
    const Key second = first + tt.entryCount();  // The same slot
    TTEntry entry;
    tt.store(first, Move{}, 10, 5, TTFlag::EXACT);
    tt.store(second, Move{}, 20, 0, TTFlag::EXACT);
    EXPECT_TRUE(tt.probe(first, entry));
    tt.store(second, Move{}, 20, 1, TTFlag::EXACT);
    EXPECT_TRUE(tt.probe(second, entry));
}

// -----------------------------------------------------------------------------
// Transposition table clusters: replacement, ageing and what an entry keeps
// -----------------------------------------------------------------------------
namespace {

// Distinct positions that all fall into one cluster
Key sameCluster(int i) { return (static_cast<Key>(i) << 48) | 5; }

bool holds(const TranspositionTable& table, int i) {
    TTEntry entry;
    return table.probe(sameCluster(i), entry);
}

}  // namespace

TEST_F(SearchTest, FullClusterGivesUpItsShallowestEntry) {
    const int depths[] = {9, 3, 7, 8};
    for (int i = 0; i < 4; ++i) tt.store(sameCluster(i), Move{}, 0, depths[i], TTFlag::EXACT);
    for (int i = 0; i < 4; ++i) ASSERT_TRUE(holds(tt, i)) << i;

    tt.store(sameCluster(4), Move{}, 0, 1, TTFlag::EXACT);
    EXPECT_TRUE(holds(tt, 4));
    EXPECT_FALSE(holds(tt, 1));
    for (int i : {0, 2, 3}) EXPECT_TRUE(holds(tt, i)) << i;
}

TEST_F(SearchTest, EntriesOfEarlierSearchesAgeOut) {
    tt.store(sameCluster(0), Move{}, 0, 8, TTFlag::EXACT);
    for (int search = 0; search < 3; ++search) tt.newSearch();
    for (int i = 1; i < 4; ++i) tt.store(sameCluster(i), Move{}, 0, 2, TTFlag::EXACT);

    tt.store(sameCluster(4), Move{}, 0, 1, TTFlag::EXACT);
    EXPECT_FALSE(holds(tt, 0));  // Deepest, but three searches old
    for (int i = 1; i < 5; ++i) EXPECT_TRUE(holds(tt, i)) << i;
}

TEST_F(SearchTest, SamePositionKeepsAClearlyDeeperResultOfThisSearch) {
    const Move first(Square::SQ_E2, Square::SQ_E4);
    tt.store(1, first, 10, 9, TTFlag::EXACT);
    TTEntry entry;

    tt.store(1, Move{}, 20, 0, TTFlag::LOWERBOUND);
    ASSERT_TRUE(tt.probe(1, entry));
    EXPECT_EQ(entry.depth, 9);

    tt.store(1, Move{}, 30, 8, TTFlag::LOWERBOUND);  // Not clearly shallower
    ASSERT_TRUE(tt.probe(1, entry));
    EXPECT_EQ(entry.score, 30);
    EXPECT_EQ(entry.bestMove, first);  // A result without a move keeps the old one

    tt.newSearch();
    tt.store(1, Move{}, 40, 0, TTFlag::UPPERBOUND);
    ASSERT_TRUE(tt.probe(1, entry));
    EXPECT_EQ(entry.depth, 0);
    EXPECT_EQ(entry.bestMove, first);
}

TEST_F(SearchTest, CacheStoresTheEvaluationSaturatedAndTheFullScore) {
    TTEntry entry;
    tt.store(1, Move{}, Score::mateIn(3), 4, TTFlag::EXACT, -123);
    ASSERT_TRUE(tt.probe(1, entry));
    EXPECT_EQ(entry.score, Score::mateIn(3));
    EXPECT_EQ(entry.eval, -123);

    tt.store(1, Move{}, 5, 4, TTFlag::EXACT);  // No evaluation: the known one stays
    ASSERT_TRUE(tt.probe(1, entry));
    EXPECT_EQ(entry.eval, -123);

    tt.store(2, Move{}, 0, 1, TTFlag::EXACT, 80'000);
    ASSERT_TRUE(tt.probe(2, entry));
    EXPECT_EQ(entry.eval, TTEntry::kMaxEval);
    tt.store(3, Move{}, 0, 1, TTFlag::EXACT, -80'000);
    ASSERT_TRUE(tt.probe(3, entry));
    EXPECT_EQ(entry.eval, -TTEntry::kMaxEval);
    tt.store(4, Move{}, 0, 1, TTFlag::EXACT);
    ASSERT_TRUE(tt.probe(4, entry));
    EXPECT_EQ(entry.eval, TTEntry::kNoEval);
}

TEST_F(SearchTest, QuiescenceReusesTheCachedEvaluation) {
    Board board;
    board.setStartingPosition();
    MoveList moves;
    generateLegalMoves(board, moves);
    for (const Move& m : moves) {  // A bound that settles nothing, with a marked evaluation
        Board child = board;
        child.makeMove(m);
        tt.store(child.key(), Move{}, 5000, 0, TTFlag::UPPERBOUND, -500);
    }
    EXPECT_EQ(Search(tt).think(board, 1).score, 500);
}

// -----------------------------------------------------------------------------
// Continuation and capture history
// -----------------------------------------------------------------------------
namespace {

struct HistoryTotals {
    long long continuation{0};  // Sum of magnitudes
    long long capture{0};
    int largest{0};
};

HistoryTotals totals(const MoveHistories& histories) {
    HistoryTotals result;
    auto count = [&](int entry, long long& sum) {
        sum += std::abs(entry);
        result.largest = std::max(result.largest, std::abs(entry));
    };
    for (int earlier = 0; earlier < 12; ++earlier) {
        for (int at = 0; at < 64; ++at) {
            const auto& table =
                histories.after(static_cast<Piece>(earlier), static_cast<Square>(at));
            for (const auto& byPiece : table) {
                for (int entry : byPiece) count(entry, result.continuation);
            }
        }
    }
    for (int piece = 0; piece < 12; ++piece) {
        for (int to = 0; to < 64; ++to) {
            for (int victim = 0; victim < 6; ++victim) {
                count(histories.capture(static_cast<Piece>(piece), static_cast<Square>(to),
                                        static_cast<PieceType>(victim)),
                      result.capture);
            }
        }
    }
    return result;
}

}  // namespace

TEST_F(SearchTest, ShortHistoryEntriesStayWithinTheirBound) {
    MoveHistories histories;
    int16_t& follow = histories.after(Piece::W_KNIGHT, Square::SQ_F3)[7][20];
    int16_t& capture = histories.capture(Piece::B_QUEEN, Square::SQ_D4, PieceType::ROOK);
    for (int sign : {1, -1}) {
        for (int i = 0; i < 5000; ++i) {
            const int bonus = sign * (i % 7 == 0 ? 1'000'000 : 900);
            addBonus(follow, bonus);
            addBonus(capture, bonus);
            ASSERT_LE(std::abs(follow), kMaxHistory) << i;
            ASSERT_LE(std::abs(capture), kMaxHistory) << i;
        }
        EXPECT_GT(sign * follow, kMaxHistory / 2);
        EXPECT_GT(sign * capture, kMaxHistory / 2);
    }
}

TEST_F(SearchTest, SearchFillsFadesAndClearsTheMoveHistories) {
    Board board;
    ASSERT_TRUE(board.setFen(kKiwipete));
    Search search(tt);
    search.think(board, 9);
    const HistoryTotals filled = totals(search.histories());
    EXPECT_GT(filled.continuation, 0);
    EXPECT_GT(filled.capture, 0);
    EXPECT_LE(filled.largest, Search::kMaxHistory);

    search.think(board, 0);  // Only the preparation runs
    const HistoryTotals faded = totals(search.histories());
    EXPECT_LT(faded.continuation, filled.continuation);
    EXPECT_LT(faded.capture, filled.capture);
    EXPECT_GT(faded.continuation, 0);

    search.clear();
    const HistoryTotals cleared = totals(search.histories());
    EXPECT_EQ(cleared.continuation, 0);
    EXPECT_EQ(cleared.capture, 0);
}

// -----------------------------------------------------------------------------
// Singular extensions
// -----------------------------------------------------------------------------
TEST_F(SearchTest, SingularSearchNeverLeavesOutTheOnlyMove) {
    TTEntry entry;
    entry.bestMove = Move(Square::SQ_E2, Square::SQ_E4);
    entry.depth = 8;
    entry.flag = TTFlag::LOWERBOUND;
    EXPECT_TRUE(Search::isSingularCandidate(entry, 8, 2));
    EXPECT_FALSE(Search::isSingularCandidate(entry, 8, 1));
    EXPECT_FALSE(Search::isSingularCandidate(entry, 6, 30));   // Too shallow a node
    EXPECT_FALSE(Search::isSingularCandidate(entry, 12, 30));  // Too shallow a bound

    entry.flag = TTFlag::UPPERBOUND;
    EXPECT_FALSE(Search::isSingularCandidate(entry, 8, 30));
    entry.flag = TTFlag::EXACT;
    EXPECT_TRUE(Search::isSingularCandidate(entry, 8, 30));
    entry.score = Score::mateIn(5);
    EXPECT_FALSE(Search::isSingularCandidate(entry, 8, 30));
    entry.score = 0;
    entry.bestMove = Move{};
    EXPECT_FALSE(Search::isSingularCandidate(entry, 8, 30));
}

TEST_F(SearchTest, SingularSearchNeverRecursesIntoItself) {
    Board board;
    ASSERT_TRUE(board.setFen(kKiwipete));
    Search search(tt);
    search.think(board, 12);
    EXPECT_GT(search.singularSearches(), 0);
    EXPECT_EQ(search.deepestSingularNesting(), 1);
}

// -----------------------------------------------------------------------------
// An unfinished depth may still change the move, though not the depth reported
// The node limit stands in for the clock, so the same searches happen every time
// -----------------------------------------------------------------------------
TEST_F(SearchTest, UnfinishedDepthGivesABetterMoveItFinished) {
    const char* fens[] = {kKiwipete, STARTING_FEN,
                          "1nk1r1r1/pp2n1pp/4p3/q2pPp1N/b1pP1P2/B1P2R2/2P1B1PP/R2Q2K1 w - - 0 1",
                          "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
                          "r2q1rk1/1b1nbppp/p2ppn2/1p6/3NPP2/1BN1B3/PPP1Q1PP/R4RK1 w - - 0 12"};
    int changed = 0;
    for (long long limit = 1000; limit <= 40'000; limit += 130) {
        Board board;
        ASSERT_TRUE(board.setFen(fens[limit / 130 % 5]));
        const Board root = board;
        tt.clear();
        std::vector<SearchInfo> reports;
        const SearchInfo info =
            Search(tt).think(board, SearchLimits{64, 0, 0, limit}, {},
                             [&](const SearchInfo& r) { reports.push_back(r); });
        ASSERT_FALSE(reports.empty()) << limit;
        EXPECT_EQ(reports.back().bestMove, info.bestMove) << limit;  // The last word
        EXPECT_EQ(reports.back().score, info.score) << limit;
        if (info.depth == 0) continue;
        expectPlayablePv(root, info);

        if (reports.size() < 2) continue;
        const SearchInfo& before = reports[reports.size() - 2];
        if (before.depth != info.depth) continue;  // Nothing came of the unfinished depth
        ++changed;
        EXPECT_NE(info.bestMove, before.bestMove) << limit;
    }
    EXPECT_GT(changed, 0);
}

// Every field follows from the key and the stored move, so an entry mixed from two writes
// is found out. Four threads fight over one cluster, which holds four of the eight keys
TEST(TranspositionTableTest, EntriesWrittenByManyThreadsAreWholeOrAbsent) {
    TranspositionTable tt{1};
    const auto keyOf = [](uint32_t i) { return (Key{i} + 1) * 0x9E37'79B9'0000'0000; };
    const auto entryOf = [](Key key, uint16_t v) {
        TTEntry entry;
        entry.bestMove = Move(static_cast<Square>(v & 63), static_cast<Square>((v >> 6) & 63),
                              static_cast<MoveFlag>(v >> 12));
        entry.score = static_cast<int>(static_cast<uint32_t>(key >> 32) ^ (v * 40'503u));
        entry.depth = v % 7;
        entry.flag = static_cast<TTFlag>(1 + v % 3);
        entry.eval = v % 20'000;
        return entry;
    };
    std::atomic<int> torn{0};
    std::atomic<int> hits{0};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            uint32_t state = t + 1;
            for (int i = 0; i < 200'000; ++i) {
                state = state * 1'664'525 + 1'013'904'223;
                const Key key = keyOf((state >> 8) % 8);
                const auto v = static_cast<uint16_t>(state >> 16 | 1);  // Never the null move
                const TTEntry wrote = entryOf(key, v);
                tt.store(key, wrote.bestMove, wrote.score, wrote.depth, wrote.flag, wrote.eval);

                TTEntry read;
                if (!tt.probe(keyOf(state % 8), read)) continue;
                ++hits;
                const TTEntry whole = entryOf(read.key, read.bestMove.raw());
                if (read.score != whole.score || read.depth != whole.depth ||
                    read.flag != whole.flag || read.eval != whole.eval) {
                    ++torn;
                }
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    EXPECT_EQ(torn, 0);
    EXPECT_GT(hits, 0);
}


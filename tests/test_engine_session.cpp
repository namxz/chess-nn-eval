#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "engine_session.hpp"
#include "movegen.hpp"

namespace {

// Index of the first float of each section in the weights payload
constexpr size_t L1_WEIGHTS = 0;
constexpr size_t L1_BIASES = NN::INPUT_FEATURES * NN::HIDDEN_NEURONS;
constexpr size_t L2_WEIGHTS = L1_BIASES + NN::HIDDEN_NEURONS;
constexpr size_t L2_BIAS = L2_WEIGHTS + NN::L2_INPUTS;

void setWeight(std::vector<unsigned char>& bytes, size_t index, float value) {
    std::memcpy(bytes.data() + 2 * sizeof(uint32_t) + index * sizeof(float), &value, sizeof(value));
}

// Synthetic weights that evaluate every position to 'bias' (side to move's view)
std::vector<unsigned char> makeWeights(float bias) {
    std::vector<unsigned char> bytes(NN::WEIGHTS_FILE_SIZE, 0);
    const uint32_t header[2] = {NN::MAGIC_HEADER, NN::WEIGHTS_VERSION};
    std::memcpy(bytes.data(), header, sizeof(header));
    setWeight(bytes, L2_BIAS, bias);
    return bytes;
}

}  // namespace

class EngineSessionTest : public ::testing::Test {
protected:
    EngineSession session{1};  // 1 MB transposition table

    void play(const std::vector<std::string>& moves) {
        for (const auto& m : moves) ASSERT_TRUE(session.applyMove(m)) << m;
    }
};

// -----------------------------------------------------------------------------
// Position & moves
// -----------------------------------------------------------------------------

TEST_F(EngineSessionTest, StartsFromInitialPosition) {
    EXPECT_EQ(session.fen(), STARTING_FEN);
    EXPECT_EQ(session.legalMoves().size(), 20u);
    EXPECT_EQ(session.status(), GameStatus::ONGOING);
    EXPECT_FALSE(session.inCheck());
    EXPECT_EQ(session.gameHistory().size(), 1u);
}

TEST_F(EngineSessionTest, AppliesOnlyLegalMoves) {
    EXPECT_TRUE(session.applyMove("e2e4"));
    EXPECT_EQ(session.fen(), "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");

    const std::string before = session.fen();
    for (const char* bad : {"e4e5", "e7e4", "", "0000", "e7e5q", "garbage"}) {
        EXPECT_FALSE(session.applyMove(bad)) << bad;
    }
    EXPECT_EQ(session.fen(), before);
    EXPECT_EQ(session.gameHistory().size(), 2u);
}

TEST_F(EngineSessionTest, PromotionRequiresPieceSuffix) {
    ASSERT_TRUE(session.setPosition("8/P6k/8/8/8/8/8/K7 w - - 0 1"));
    auto moves = session.legalMoves();
    EXPECT_NE(std::find(moves.begin(), moves.end(), "a7a8n"), moves.end());
    EXPECT_FALSE(session.applyMove("a7a8"));
    EXPECT_TRUE(session.applyMove("a7a8n"));
    EXPECT_EQ(session.fen(), "N7/7k/8/8/8/8/8/K7 b - - 0 1");
}

TEST_F(EngineSessionTest, NewGameResetsPositionAndHistory) {
    play({"e2e4", "e7e5"});
    session.newGame();
    EXPECT_EQ(session.fen(), STARTING_FEN);
    EXPECT_EQ(session.gameHistory().size(), 1u);
}

TEST_F(EngineSessionTest, HalfmoveClockCountsQuietMovesOnly) {
    play({"g1f3", "g8f6"});
    EXPECT_EQ(session.board().halfmoveClock(), 2);
    play({"e2e4"});  // Pawn move
    EXPECT_EQ(session.board().halfmoveClock(), 0);
    play({"b8c6"});
    EXPECT_EQ(session.board().halfmoveClock(), 1);
    play({"d2d3", "h8g8", "c1g5", "g8h8", "g5f6"});  // Ends on a capture
    EXPECT_EQ(session.board().halfmoveClock(), 0);

    ASSERT_TRUE(session.setPosition("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 7 20"));
    play({"e1g1"});  // Castling is a quiet move
    EXPECT_EQ(session.fen(), "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 8 20");
}

TEST_F(EngineSessionTest, CountersAfterSpecialCapturesAndBlackMoves) {
    // En passant capture resets the halfmove clock
    ASSERT_TRUE(session.setPosition("4k3/8/8/3pP3/8/8/8/4K3 w - d6 5 10"));
    play({"e5d6"});
    EXPECT_EQ(session.fen(), "4k3/8/3P4/8/8/8/8/4K3 b - - 0 10");

    // So does a promotion capture; Black's reply then increments the fullmove number
    ASSERT_TRUE(session.setPosition("1n2k3/P7/8/8/8/8/8/4K3 w - - 9 30"));
    play({"a7b8q"});
    EXPECT_EQ(session.fen(), "1Q2k3/8/8/8/8/8/8/4K3 b - - 0 30");
    play({"e8d7"});
    EXPECT_EQ(session.fen(), "1Q6/3k4/8/8/8/8/8/4K3 w - - 1 31");
}

// -----------------------------------------------------------------------------
// FEN validation
// -----------------------------------------------------------------------------

TEST_F(EngineSessionTest, RejectsMalformedFenWithoutChangingState) {
    play({"e2e4"});
    const std::string before = session.fen();

    const std::vector<std::string> invalid = {
        "",
        "not a fen",
        "4k3/8/8/8/8/8/8/4K3 w",                  // Missing fields
        "4k3/8/8/8/8/8/4K3 w - - 0 1",            // Seven ranks
        "4k3/8/8/8/8/8/8/8/4K3 w - - 0 1",        // Nine ranks
        "4k3/8/8/8/8/8/8/4K2 w - - 0 1",          // Short rank
        "4k3/8/8/8/8/8/8/4K4 w - - 0 1",          // Long rank
        "4k3/9/8/8/8/8/8/4K3 w - - 0 1",          // Digit out of range
        "4k3/8/8/8/8/8/8/4KX2 w - - 0 1",         // Unknown piece
        "8/8/8/8/8/8/8/4K3 w - - 0 1",            // Missing king
        "4k3/8/8/8/8/8/8/3KK3 w - - 0 1",         // Two kings
        "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",         // Pawn on rank 8
        "4k3/8/8/8/8/8/8/p3K3 w - - 0 1",         // Pawn on rank 1
        "4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1",  // Nine pawns
        "4k3/8/8/8/QQQQQQQQ/QQQQQQQQ/8/4K3 b - - 0 1",  // Seventeen pieces
        "4k3/8/8/8/8/8/8/4K3 x - - 0 1",          // Side to move
        "r3k2r/8/8/8/8/8/8/R3K2R w KX - 0 1",     // Castling
        "r3k2r/8/8/8/8/8/8/R3K2R w KK - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - z9 0 1",         // En passant
        "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",         // No pawn to capture
        "4k3/8/8/8/4P3/8/8/4K3 w - e3 0 1",       // Wrong side
        "4k3/8/8/8/8/8/8/4K3 w - - x 1",          // Counters
        "4k3/8/8/8/8/8/8/4K3 w - - -1 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1x",
        "4k3/8/8/8/8/8/8/4K3 w - - 99999999999999999999 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",
        "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",        // Side not to move is in check
        "8/8/8/8/8/8/3kK3/8 w - - 0 1",           // Adjacent kings
    };
    for (const auto& fen : invalid) {
        EXPECT_FALSE(session.setPosition(fen)) << fen;
        EXPECT_EQ(session.fen(), before) << fen;
    }
    EXPECT_EQ(session.gameHistory().size(), 2u);
}

TEST_F(EngineSessionTest, AcceptsFenWithOmittedCounters) {
    EXPECT_TRUE(session.setPosition("4k3/8/8/8/8/8/8/4K3 b - -"));
    EXPECT_EQ(session.fen(), "4k3/8/8/8/8/8/8/4K3 b - - 0 1");
    EXPECT_TRUE(session.setPosition("4k3/8/8/8/8/8/8/4K3 w - - 12"));
    EXPECT_EQ(session.fen(), "4k3/8/8/8/8/8/8/4K3 w - - 12 1");

    // Any run of whitespace separates fields, also around the whole text
    EXPECT_TRUE(session.setPosition(" \t4k3/8/8/8/8/8/8/4K3  b\n-\r\n- 3 \v\f 9 \n"));
    EXPECT_EQ(session.fen(), "4k3/8/8/8/8/8/8/4K3 b - - 3 9");
}

TEST_F(EngineSessionTest, DropsCastlingRightsWithoutKingOrRook) {
    ASSERT_TRUE(session.setPosition("r2k3r/8/8/8/8/8/8/4K2R w KQkq - 0 1"));
    EXPECT_EQ(session.fen(), "r2k3r/8/8/8/8/8/8/4K2R w K - 0 1");
    EXPECT_FALSE(session.applyMove("e1c1"));
    EXPECT_TRUE(session.applyMove("e1g1"));
}

// -----------------------------------------------------------------------------
// Game status
// -----------------------------------------------------------------------------

TEST_F(EngineSessionTest, ReportsCheckAndCheckmate) {
    play({"e2e4", "f7f6", "d1h5"});
    EXPECT_TRUE(session.inCheck());
    EXPECT_EQ(session.status(), GameStatus::ONGOING);

    session.newGame();
    play({"f2f3", "e7e5", "g2g4", "d8h4"});
    EXPECT_TRUE(session.inCheck());
    EXPECT_EQ(session.status(), GameStatus::CHECKMATE);
    EXPECT_TRUE(session.legalMoves().empty());
}

TEST_F(EngineSessionTest, ReportsStalemate) {
    ASSERT_TRUE(session.setPosition("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"));
    EXPECT_FALSE(session.inCheck());
    EXPECT_EQ(session.status(), GameStatus::STALEMATE);
    EXPECT_TRUE(session.search(2).bestMove.isNull());
}

TEST_F(EngineSessionTest, ReportsThreefoldRepetition) {
    // The first occurrence carries an en passant square that no pawn can use,
    // so it must count as the same position
    play({"e2e4", "e7e5", "g1f3", "g8f6", "f3g1", "f6g8"});
    EXPECT_EQ(session.status(), GameStatus::ONGOING);
    play({"g1f3", "g8f6", "f3g1", "f6g8"});
    EXPECT_EQ(session.status(), GameStatus::DRAW_REPETITION);
}

TEST_F(EngineSessionTest, UsableEnPassantMakesPositionDistinct) {
    ASSERT_TRUE(session.setPosition("4k1n1/3p4/8/4P3/8/8/8/4K1N1 b - - 0 1"));
    play({"d7d5", "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"});
    EXPECT_EQ(session.status(), GameStatus::ONGOING);  // Third time, but first had exd6
    play({"g1f3", "g8f6", "f3g1", "f6g8"});
    EXPECT_EQ(session.status(), GameStatus::DRAW_REPETITION);
}

TEST_F(EngineSessionTest, ReportsFiftyMoveDrawUnlessMated) {
    ASSERT_TRUE(session.setPosition("4k3/8/8/8/8/8/8/R3K3 w - - 99 80"));
    EXPECT_EQ(session.status(), GameStatus::ONGOING);
    play({"a1a2"});
    EXPECT_EQ(session.status(), GameStatus::DRAW_FIFTY_MOVES);

    ASSERT_TRUE(session.setPosition("k7/8/1K6/8/8/8/8/7R w - - 99 80"));
    play({"h1h8"});
    EXPECT_EQ(session.status(), GameStatus::CHECKMATE);
}

// -----------------------------------------------------------------------------
// Weights
// -----------------------------------------------------------------------------

TEST_F(EngineSessionTest, LoadsWeightsFromUnalignedMemory) {
    std::vector<unsigned char> bytes = makeWeights(42.0f);
    bytes.insert(bytes.begin(), 0);  // Shift the payload to an odd address

    ASSERT_TRUE(session.loadWeights(bytes.data() + 1, bytes.size() - 1));
    EXPECT_TRUE(session.network().isLoaded());
    EXPECT_EQ(session.network().evaluate(session.board()), 42);
}

TEST_F(EngineSessionTest, RejectsInvalidWeightsAndKeepsPreviousOnes) {
    const auto valid = makeWeights(42.0f);
    ASSERT_TRUE(session.loadWeights(valid.data(), valid.size()));

    auto badMagic = makeWeights(7.0f);
    badMagic[0] ^= 0xFF;
    auto badVersion = makeWeights(7.0f);
    badVersion[4] ^= 0xFF;
    auto tooShort = makeWeights(7.0f);
    tooShort.pop_back();
    auto tooLong = makeWeights(7.0f);
    tooLong.push_back(0);

    for (const auto& bytes : {badMagic, badVersion, tooShort, tooLong}) {
        EXPECT_FALSE(session.loadWeights(bytes.data(), bytes.size()));
    }
    EXPECT_FALSE(session.loadWeights(valid.data(), 3));
    EXPECT_FALSE(session.loadWeights(nullptr, 0));

    EXPECT_TRUE(session.network().isLoaded());
    EXPECT_EQ(session.network().evaluate(session.board()), 42);
}

TEST_F(EngineSessionTest, ReadsEachWeightSectionFromItsOffset) {
    // Values that quantise exactly: k / 255 in layer 1 becomes k, and 6.25 cp
    // per unit of layer 2 becomes m
    constexpr size_t kingE1 = NN::featureIndex(Piece::W_KING, Square::SQ_E1);
    auto bytes = makeWeights(1000.0f);
    setWeight(bytes, L1_WEIGHTS + kingE1 * NN::HIDDEN_NEURONS + 3, 20.0f / 255);
    setWeight(bytes, L1_BIASES + 3, 30.0f / 255);
    setWeight(bytes, L1_BIASES + 7, 100.0f / 255);
    setWeight(bytes, L2_WEIGHTS + 3, 6.25f * 10);
    setWeight(bytes, L2_WEIGHTS + 7, 6.25f * 100);
    setWeight(bytes, L2_WEIGHTS + NN::HIDDEN_NEURONS + 3, 6.25f * -50);
    ASSERT_TRUE(session.loadWeights(bytes.data(), bytes.size()));

    // b2 = 1000 * 16320 / 400 = 40800; score = (Σ v*v*w2 / 255 + b2) * 400 / 16320.
    // Only White has its king on "e1" (Black's d8 is d1 in its own view), so with
    // White to move: (50² * 10 + 100² * 100 - 30² * 50) / 255 = 3843
    ASSERT_TRUE(session.setPosition("3k4/8/8/8/8/8/8/4K3 w - - 0 1"));
    EXPECT_EQ(session.network().evaluate(session.board()), 1094);

    // Black to move: its own accumulator comes first:
    // (30² * 10 + 100² * 100 - 50² * 50) / 255 = 3466
    ASSERT_TRUE(session.setPosition("3k4/8/8/8/8/8/8/4K3 b - - 0 1"));
    EXPECT_EQ(session.network().evaluate(session.board()), 1084);

    // Without that king: (30² * 10 + 100² * 100 - 30² * 50) / 255 = 3780
    ASSERT_TRUE(session.setPosition("3k4/8/8/8/8/8/8/3K4 w - - 0 1"));
    EXPECT_EQ(session.network().evaluate(session.board()), 1092);
}

TEST_F(EngineSessionTest, RejectsNonFiniteWeights) {
    const auto valid = makeWeights(42.0f);
    ASSERT_TRUE(session.loadWeights(valid.data(), valid.size()));

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    NN::Network network;
    for (size_t index : {L1_WEIGHTS, L1_BIASES, L2_WEIGHTS, L2_BIAS}) {
        for (float value : {inf, -inf, nan}) {
            auto bytes = makeWeights(7.0f);
            setWeight(bytes, index, value);
            EXPECT_EQ(network.loadFromMemory(bytes.data(), bytes.size()),
                      NN::LoadResult::BAD_VALUE);
            EXPECT_FALSE(session.loadWeights(bytes.data(), bytes.size()));
        }
    }
    EXPECT_FALSE(network.isLoaded());
    EXPECT_EQ(session.network().evaluate(session.board()), 42);
}

TEST_F(EngineSessionTest, ClampsExtremeEvaluationsBelowMate) {
    auto evaluateStart = [&](const std::vector<unsigned char>& bytes) {
        EXPECT_TRUE(session.loadWeights(bytes.data(), bytes.size()));
        return session.network().evaluate(session.board());
    };
    EXPECT_EQ(evaluateStart(makeWeights(1e30f)), Score::MATE_BOUND - 1);
    EXPECT_EQ(evaluateStart(makeWeights(-1e30f)), -(Score::MATE_BOUND - 1));

    // Finite weights far beyond the integer range, then two that cancel out
    auto bytes = makeWeights(0.0f);
    setWeight(bytes, L1_BIASES, 3e38f);
    setWeight(bytes, L2_WEIGHTS, 3e38f);
    EXPECT_EQ(evaluateStart(bytes), Score::MATE_BOUND - 1);
    setWeight(bytes, L1_BIASES + 1, 3e38f);
    setWeight(bytes, L2_WEIGHTS + 1, -3e38f);
    EXPECT_EQ(evaluateStart(bytes), 0);
}

TEST_F(EngineSessionTest, ChangingWeightsDiscardsCachedScores) {
    const auto first = makeWeights(42.0f);
    ASSERT_TRUE(session.loadWeights(first.data(), first.size()));
    // Every leaf scores the bias for its own side to move, and depth 3 is odd
    EXPECT_EQ(session.search(3).score, -42);

    const auto second = makeWeights(7.0f);
    ASSERT_TRUE(session.loadWeights(second.data(), second.size()));
    EXPECT_EQ(session.search(3).score, -7);

    NN::Network third;
    const auto bytes = makeWeights(-5.0f);
    ASSERT_EQ(third.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);
    ASSERT_TRUE(session.setNetwork(third));
    EXPECT_EQ(session.search(3).score, 5);
}

TEST_F(EngineSessionTest, ChangingWeightsDiscardsCachedEvaluations) {
    session.search(4);  // Caches classical evaluations, about 0 near the start
    const auto weights = makeWeights(500.0f);
    ASSERT_TRUE(session.loadWeights(weights.data(), weights.size()));
    // A surviving evaluation would take the place of the network's
    EXPECT_EQ(session.search(1).score, -500);
}

// Histories and corrections belong to the evaluation they were learned with
TEST_F(EngineSessionTest, ChangingWeightsForgetsWhatSearchesLearned) {
    const auto weights = makeWeights(20.0f);
    EngineSession fresh{1};
    ASSERT_TRUE(fresh.loadWeights(weights.data(), weights.size()));
    const long long expected = fresh.search(7).nodes;

    session.search(7);
    ASSERT_TRUE(session.loadWeights(weights.data(), weights.size()));
    EXPECT_EQ(session.search(7).nodes, expected);

    NN::Network network;
    ASSERT_EQ(network.loadFromMemory(weights.data(), weights.size()), NN::LoadResult::OK);
    ASSERT_TRUE(session.setNetwork(network));
    EXPECT_EQ(session.search(7).nodes, expected);
}

// -----------------------------------------------------------------------------
// Search
// -----------------------------------------------------------------------------

TEST_F(EngineSessionTest, SearchReportsEveryCompletedDepth) {
    std::vector<SearchInfo> reports;
    SearchInfo result =
        session.search(4, 0, [&](const SearchInfo& info) { reports.push_back(info); });

    ASSERT_EQ(reports.size(), 4u);
    for (size_t i = 0; i < reports.size(); ++i) {
        EXPECT_EQ(reports[i].depth, static_cast<int>(i) + 1);
        EXPECT_FALSE(reports[i].bestMove.isNull());
    }
    EXPECT_EQ(reports.back().bestMove, result.bestMove);
    EXPECT_EQ(reports.back().score, result.score);
    EXPECT_EQ(reports.back().nodes, result.nodes);
    EXPECT_EQ(session.fen(), STARTING_FEN);  // Searching must not play a move

    // The callback must not influence the search itself
    EngineSession silent{1};
    SearchInfo expected = silent.search(4);
    EXPECT_EQ(expected.bestMove, result.bestMove);
    EXPECT_EQ(expected.score, result.score);
    EXPECT_EQ(expected.nodes, result.nodes);
}

TEST_F(EngineSessionTest, CallbackCannotChangeSessionDuringSearch) {
    const auto weights = makeWeights(42.0f);
    const std::string before = session.fen();
    int calls = 0;

    SearchInfo result = session.search(4, 0, [&](const SearchInfo&) {
        ++calls;
        EXPECT_FALSE(session.newGame());
        EXPECT_FALSE(session.setPosition("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
        EXPECT_FALSE(session.applyMove("e2e4"));
        EXPECT_FALSE(session.loadWeights(weights.data(), weights.size()));
        EXPECT_FALSE(session.setNetwork(session.network()));
        EXPECT_EQ(session.search(2).depth, 0);
        EXPECT_EQ(session.fen(), before);  // Queries still work
    });
    EXPECT_EQ(calls, 4);
    EXPECT_FALSE(session.network().isLoaded());

    EngineSession undisturbed{1};
    SearchInfo expected = undisturbed.search(4);
    EXPECT_EQ(result.bestMove, expected.bestMove);
    EXPECT_EQ(result.score, expected.score);
    EXPECT_EQ(result.nodes, expected.nodes);

    EXPECT_TRUE(session.applyMove("e2e4"));  // Accepted again afterwards
}

TEST_F(EngineSessionTest, NewGameMakesSearchesRepeatable) {
    SearchInfo first = session.search(5);

    play({"e2e4", "e7e5", "g1f3"});
    session.search(5);
    ASSERT_TRUE(session.newGame());

    SearchInfo again = session.search(5);
    EXPECT_EQ(again.bestMove, first.bestMove);
    EXPECT_EQ(again.score, first.score);
    EXPECT_EQ(again.nodes, first.nodes);
}

TEST_F(EngineSessionTest, SearchStopsAtTimeLimit) {
    // The search stops after the first depth that ends past half the limit (500 ms).
    // Depths 1 and 2 take milliseconds; sleeping in depth 2's callback makes it
    // the one that crosses the line, whatever the speed of the machine.
    SearchInfo info = session.search(6, 1000, [](const SearchInfo& report) {
        if (report.depth == 2) std::this_thread::sleep_for(std::chrono::milliseconds(600));
    });
    EXPECT_EQ(info.depth, 2);
}

// -----------------------------------------------------------------------------
// Transposition table size
// -----------------------------------------------------------------------------

TEST_F(EngineSessionTest, ResizesHashButNotDuringSearch) {
    const size_t small = session.hashEntries();
    ASSERT_TRUE(session.setHashSize(4));
    EXPECT_EQ(session.hashEntries(), small * 4);
    ASSERT_TRUE(session.setHashSize(0));  // Clamped
    EXPECT_EQ(session.hashEntries(), small);

    session.search(1, 0, [&](const SearchInfo&) {
        EXPECT_FALSE(session.setHashSize(4));
        EXPECT_EQ(session.hashEntries(), small);
    });
}

TEST(TranspositionTableTest, FailedResizeKeepsTheOldTable) {
    TranspositionTable tt{1};
    tt.store(42, Move{}, 7, 3, TTFlag::EXACT);
    const size_t entries = tt.entryCount();

    // More entries than a vector can hold, so this throws on every machine
    EXPECT_ANY_THROW(tt.resize(std::numeric_limits<size_t>::max() / (1024 * 1024)));

    EXPECT_EQ(tt.entryCount(), entries);
    TTEntry entry;
    ASSERT_TRUE(tt.probe(42, entry));
    EXPECT_EQ(entry.score, 7);
}

// -----------------------------------------------------------------------------
// Dead positions and large counters
// -----------------------------------------------------------------------------

TEST(BoardRulesTest, RecognisesDeadPositions) {
    initAttackTables();
    Board board;
    for (const char* fen : {"4k3/8/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/1N2K3 w - - 0 1",
                            "4kb2/8/8/8/8/8/8/4K3 w - - 0 1",
                            "4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1",     // One square colour
                            "4k3/8/8/8/8/B7/8/2B1K3 w - - 0 1"}) {
        ASSERT_TRUE(board.setFen(fen)) << fen;
        EXPECT_TRUE(board.isDeadPosition()) << fen;
    }
    for (const char* fen :
         {"2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1",  // Opposite colours
          "4k3/8/8/8/8/8/8/1NN1K3 w - - 0 1", "1n2k3/8/8/8/8/8/8/1N2K3 w - - 0 1",
          "1n2k3/8/8/8/8/8/8/2B1K3 w - - 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
          "4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"}) {
        ASSERT_TRUE(board.setFen(fen)) << fen;
        EXPECT_FALSE(board.isDeadPosition()) << fen;
    }
}

TEST_F(EngineSessionTest, ReadsBackEveryCounterItPrints) {
    ASSERT_TRUE(session.setPosition("4k3/8/8/8/8/8/8/4K3 w - - 9999 9999"));
    play({"e1d1", "e8d8"});
    EXPECT_EQ(session.fen(), "3k4/8/8/8/8/8/8/3K4 w - - 10001 10000");
    ASSERT_TRUE(session.setPosition(session.fen()));

    // At the largest int the counters stop instead of overflowing
    const std::string last = "4k3/8/8/8/8/8/8/4K3 b - - 2147483647 2147483647";
    ASSERT_TRUE(session.setPosition(last));
    EXPECT_EQ(session.fen(), last);
    play({"e8d8"});
    EXPECT_EQ(session.fen(), "3k4/8/8/8/8/8/8/4K3 w - - 2147483647 2147483647");

    EXPECT_FALSE(session.setPosition("4k3/8/8/8/8/8/8/4K3 w - - 2147483648 1"));
    EXPECT_FALSE(session.setPosition("4k3/8/8/8/8/8/8/4K3 w - - 0 2147483648"));
}

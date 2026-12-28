#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "engine_api.h"
#include "network.hpp"

namespace {

struct Report {
    int depth;
    int scoreCp;
    int mate;
    double nodes;
    double elapsedMs;
    std::string bestMove;
    std::string pv;
};

void collect(void* userData, int depth, int scoreCp, int mate, double nodes, double elapsedMs,
             const char* bestMove, const char* pv) {
    static_cast<std::vector<Report>*>(userData)->push_back(
        {depth, scoreCp, mate, nodes, elapsedMs, bestMove, pv});
}

std::vector<std::string> splitMoves(const std::string& text) {
    std::vector<std::string> moves;
    std::istringstream stream(text);
    for (std::string move; stream >> move;) moves.push_back(move);
    return moves;
}

constexpr const char* START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

}  // namespace

class EngineApiTest : public ::testing::Test {
protected:
    ChessEngine* engine{nullptr};
    std::vector<Report> reports;

    void SetUp() override {
        engine = chess_create(1);
        ASSERT_NE(engine, nullptr);
    }
    void TearDown() override { chess_destroy(engine); }

    void play(const std::vector<std::string>& moves) {
        for (const auto& m : moves) ASSERT_EQ(chess_apply_move(engine, m.c_str()), CHESS_OK) << m;
    }
};

TEST_F(EngineApiTest, StartsFromInitialPosition) {
    EXPECT_EQ(CHESS_API_VERSION, 2);
    EXPECT_EQ(chess_api_version(), CHESS_API_VERSION);
    EXPECT_STREQ(chess_fen(engine), START);
    EXPECT_EQ(chess_status(engine), CHESS_STATUS_ONGOING);
    EXPECT_EQ(chess_in_check(engine), 0);

    const std::string moves = chess_legal_moves(engine);
    EXPECT_EQ(moves.size(), 20u * 4 + 19);  // 20 moves separated by single spaces
    EXPECT_NE((" " + moves + " ").find(" e2e4 "), std::string::npos);
}

TEST_F(EngineApiTest, ClampsTableSize) {
    for (int size : {std::numeric_limits<int>::min(), 0, std::numeric_limits<int>::max()}) {
        ChessEngine* other = chess_create(size);
        ASSERT_NE(other, nullptr) << size;
        EXPECT_STREQ(chess_fen(other), START);
        chess_destroy(other);
    }
}

TEST_F(EngineApiTest, NullHandleIsSafeEverywhere) {
    chess_destroy(nullptr);
    EXPECT_EQ(chess_new_game(nullptr), CHESS_ERR_NULL_HANDLE);
    EXPECT_EQ(chess_set_fen(nullptr, START), CHESS_ERR_NULL_HANDLE);
    EXPECT_EQ(chess_apply_move(nullptr, "e2e4"), CHESS_ERR_NULL_HANDLE);
    EXPECT_EQ(chess_load_weights(nullptr, START, 1), CHESS_ERR_NULL_HANDLE);
    EXPECT_EQ(chess_fen(nullptr), nullptr);
    EXPECT_EQ(chess_legal_moves(nullptr), nullptr);
    EXPECT_EQ(chess_status(nullptr), CHESS_ERR_NULL_HANDLE);
    EXPECT_EQ(chess_in_check(nullptr), CHESS_ERR_NULL_HANDLE);
    EXPECT_EQ(chess_search(nullptr, 1, 0, collect, &reports), CHESS_ERR_NULL_HANDLE);
    EXPECT_TRUE(reports.empty());
}

TEST_F(EngineApiTest, InvalidArgumentsLeaveStateUnchanged) {
    play({"e2e4"});
    const std::string before = chess_fen(engine);

    EXPECT_EQ(chess_set_fen(engine, nullptr), CHESS_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(chess_set_fen(engine, "nonsense"), CHESS_ERR_INVALID_FEN);
    EXPECT_EQ(chess_apply_move(engine, nullptr), CHESS_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(chess_apply_move(engine, "e2e4"), CHESS_ERR_ILLEGAL_MOVE);
    EXPECT_EQ(chess_load_weights(engine, nullptr, 0), CHESS_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(chess_load_weights(engine, "short", 5), CHESS_ERR_INVALID_WEIGHTS);
    EXPECT_EQ(chess_search(engine, 1, 0, nullptr, nullptr), CHESS_ERR_INVALID_ARGUMENT);

    EXPECT_EQ(chess_fen(engine), before);
}

TEST_F(EngineApiTest, SetFenAndNewGame) {
    const char* fen = "4k3/8/8/8/8/8/8/R3K3 w Q - 3 20";
    EXPECT_EQ(chess_set_fen(engine, fen), CHESS_OK);
    EXPECT_STREQ(chess_fen(engine), fen);
    EXPECT_EQ(chess_new_game(engine), CHESS_OK);
    EXPECT_STREQ(chess_fen(engine), START);
}

TEST_F(EngineApiTest, StringsStayValidUntilNextCallOnSameHandle) {
    const char* fen = chess_fen(engine);

    ChessEngine* other = chess_create(1);
    ASSERT_NE(other, nullptr);
    EXPECT_EQ(chess_apply_move(other, "e2e4"), CHESS_OK);
    EXPECT_STRNE(chess_fen(other), START);
    chess_destroy(other);

    EXPECT_STREQ(fen, START);
}

TEST_F(EngineApiTest, LoadsWeights) {
    std::vector<unsigned char> bytes(NN::WEIGHTS_FILE_SIZE, 0);
    const uint32_t header[2] = {NN::MAGIC_HEADER, NN::WEIGHTS_VERSION};
    const float bias = 42.0f;
    std::memcpy(bytes.data(), header, sizeof(header));
    std::memcpy(bytes.data() + bytes.size() - sizeof(bias), &bias, sizeof(bias));

    EXPECT_EQ(chess_load_weights(engine, bytes.data(), bytes.size()), CHESS_OK);
    ASSERT_EQ(chess_search(engine, 1, 0, collect, &reports), CHESS_OK);
    // The leaf of a depth 1 search scores +42 for its side to move, the opponent
    EXPECT_EQ(reports.back().scoreCp, -42);
}

TEST_F(EngineApiTest, ReportsEveryDepthInOrder) {
    ASSERT_EQ(chess_search(engine, 4, 0, collect, &reports), CHESS_OK);
    ASSERT_EQ(reports.size(), 4u);

    const std::string moves = " " + std::string(chess_legal_moves(engine)) + " ";
    for (size_t i = 0; i < reports.size(); ++i) {
        EXPECT_EQ(reports[i].depth, static_cast<int>(i) + 1);
        EXPECT_EQ(reports[i].mate, 0);
        EXPECT_NE(moves.find(" " + reports[i].bestMove + " "), std::string::npos);
        EXPECT_GE(reports[i].elapsedMs, i == 0 ? 0.0 : reports[i - 1].elapsedMs);
        EXPECT_GT(reports[i].nodes, i == 0 ? 0.0 : reports[i - 1].nodes);
    }
    EXPECT_STREQ(chess_fen(engine), START);
}

TEST_F(EngineApiTest, ReportsPlayablePvAtEveryDepth) {
    const char* kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    ASSERT_EQ(chess_set_fen(engine, kiwipete), CHESS_OK);
    ASSERT_EQ(chess_search(engine, 4, 0, collect, &reports), CHESS_OK);
    ASSERT_EQ(reports.size(), 4u);

    for (const Report& report : reports) {
        const std::vector<std::string> pv = splitMoves(report.pv);
        ASSERT_FALSE(pv.empty()) << "depth " << report.depth;
        EXPECT_EQ(pv.front(), report.bestMove) << "depth " << report.depth;
        EXPECT_LE(pv.size(), static_cast<size_t>(report.depth));
        EXPECT_EQ(report.pv.find("  "), std::string::npos);  // Single spaces only

        // Replaying the line on a second engine accepts every move
        ChessEngine* replay = chess_create(1);
        ASSERT_NE(replay, nullptr);
        ASSERT_EQ(chess_set_fen(replay, kiwipete), CHESS_OK);
        for (const std::string& move : pv) {
            EXPECT_EQ(chess_apply_move(replay, move.c_str()), CHESS_OK)
                << "depth " << report.depth << ": " << report.pv;
        }
        chess_destroy(replay);
    }
    // The deepest line goes past the best move, so the PV is not just best_move
    EXPECT_GE(splitMoves(reports.back().pv).size(), 2u) << reports.back().pv;
    EXPECT_STREQ(chess_fen(engine), kiwipete);
}

TEST_F(EngineApiTest, ClampsSearchDepth) {
    ASSERT_EQ(chess_search(engine, -5, 0, collect, &reports), CHESS_OK);
    ASSERT_EQ(reports.size(), 1u);
    EXPECT_EQ(reports[0].depth, CHESS_MIN_DEPTH);

    // Visit all three positions White can reach from a1. The search scores each as a
    // repetition at once, so even the maximum depth takes only a few hundred nodes
    ASSERT_EQ(chess_set_fen(engine, "7k/8/8/8/8/8/8/K7 w - - 0 1"), CHESS_OK);
    play({"a1a2", "h8h7", "a2a1", "h7h8", "a1b1", "h8h7", "b1a1", "h7h8", "a1b2", "h8h7", "b2a1",
          "h7h8"});
    reports.clear();
    ASSERT_EQ(chess_search(engine, std::numeric_limits<int>::max(), 0, collect, &reports),
              CHESS_OK);
    ASSERT_FALSE(reports.empty());
    EXPECT_EQ(reports.back().depth, CHESS_MAX_DEPTH);
}

TEST_F(EngineApiTest, ScoresAreFromSideToMove) {
    // White is a queen up: good for White to move, bad for Black to move
    ASSERT_EQ(chess_set_fen(engine, "4k3/8/8/8/8/8/8/3QK3 w - - 0 1"), CHESS_OK);
    ASSERT_EQ(chess_search(engine, 1, 0, collect, &reports), CHESS_OK);
    EXPECT_GT(reports.back().scoreCp, 500);

    ASSERT_EQ(chess_set_fen(engine, "4k3/8/8/8/8/8/8/3QK3 b - - 0 1"), CHESS_OK);
    ASSERT_EQ(chess_search(engine, 1, 0, collect, &reports), CHESS_OK);
    EXPECT_LT(reports.back().scoreCp, -500);
}

TEST_F(EngineApiTest, ReportsMateDistanceInMoves) {
    auto mateAtDepth2 = [&](const char* fen) {
        reports.clear();
        EXPECT_EQ(chess_new_game(engine), CHESS_OK);
        EXPECT_EQ(chess_set_fen(engine, fen), CHESS_OK);
        EXPECT_EQ(chess_search(engine, 2, 0, collect, &reports), CHESS_OK);
        return reports.empty() ? 0 : reports.back().mate;
    };
    EXPECT_EQ(mateAtDepth2("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"), 1);          // Ra8#
    EXPECT_EQ(mateAtDepth2("r5k1/5ppp/8/8/8/8/3Q1PPP/3R2K1 w - - 0 1"), 2);  // Qd8+ Rxd8 Rxd8#
    EXPECT_EQ(mateAtDepth2("7k/R7/8/8/8/8/8/1R5K b - - 0 1"), -1);           // ...Kg8 Rb8#
}

TEST_F(EngineApiTest, OnlyQueriesWorkInsideCallback) {
    struct Context {
        ChessEngine* engine;
        int calls;
    } context{engine, 0};

    auto onDepth = [](void* userData, int, int, int, double, double, const char* bestMove,
                      const char*) {
        auto* ctx = static_cast<Context*>(userData);
        ++ctx->calls;
        const std::string move = bestMove;
        EXPECT_EQ(chess_new_game(ctx->engine), CHESS_ERR_BUSY);
        EXPECT_EQ(chess_set_fen(ctx->engine, START), CHESS_ERR_BUSY);
        EXPECT_EQ(chess_apply_move(ctx->engine, "e2e4"), CHESS_ERR_BUSY);
        EXPECT_EQ(chess_load_weights(ctx->engine, START, 1), CHESS_ERR_BUSY);
        EXPECT_EQ(chess_search(ctx->engine, 1, 0, collect, nullptr), CHESS_ERR_BUSY);
        chess_destroy(ctx->engine);  // Ignored
        EXPECT_STREQ(chess_fen(ctx->engine), START);
        EXPECT_EQ(chess_status(ctx->engine), CHESS_STATUS_ONGOING);
        EXPECT_EQ(move, bestMove);  // Not overwritten by the queries
    };
    EXPECT_EQ(chess_search(engine, 3, 0, onDepth, &context), CHESS_OK);
    EXPECT_EQ(context.calls, 3);
    EXPECT_EQ(chess_apply_move(engine, "e2e4"), CHESS_OK);
}

TEST_F(EngineApiTest, ExceptionsDoNotCrossTheBoundary) {
    auto throwing = [](void*, int, int, int, double, double, const char*, const char*) {
        throw 1;
    };
    EXPECT_EQ(chess_search(engine, 2, 0, throwing, nullptr), CHESS_ERR_INTERNAL);
    EXPECT_EQ(chess_new_game(engine), CHESS_OK);  // Not left busy
}

TEST_F(EngineApiTest, PlaysGameToCheckmate) {
    for (const char* move : {"e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"}) {
        ASSERT_EQ(chess_apply_move(engine, move), CHESS_OK) << move;
        EXPECT_EQ(chess_status(engine), CHESS_STATUS_ONGOING) << move;
    }
    // The engine itself finds the mate
    ASSERT_EQ(chess_search(engine, 3, 0, collect, &reports), CHESS_OK);
    EXPECT_EQ(reports.back().bestMove, "h5f7");
    EXPECT_EQ(reports.back().mate, 1);
    play({reports.back().bestMove});

    EXPECT_EQ(reports.back().pv, "h5f7");  // Nothing follows mate
    EXPECT_EQ(chess_status(engine), CHESS_STATUS_CHECKMATE);
    EXPECT_EQ(chess_in_check(engine), 1);
    EXPECT_STREQ(chess_legal_moves(engine), "");
    EXPECT_EQ(chess_apply_move(engine, "e8f7"), CHESS_ERR_ILLEGAL_MOVE);
    EXPECT_EQ(chess_search(engine, 3, 0, collect, &reports), CHESS_ERR_GAME_OVER);
}

TEST_F(EngineApiTest, ShortTimeLimitStillReportsAMove) {
    // Depth 1 alone takes millions of nodes here
    ASSERT_EQ(chess_set_fen(engine,
                            "qqqqkqqq/qqqqqqqq/8/8/8/8/QQQQQQQQ/QQQQKQQQ w - - 0 1"),
              CHESS_OK);
    ASSERT_EQ(chess_search(engine, 64, 1, collect, &reports), CHESS_OK);
    ASSERT_EQ(reports.size(), 1u);
    EXPECT_EQ(reports[0].depth, 0);
    EXPECT_LT(reports[0].nodes, 1'000'000.0);
    EXPECT_EQ(reports[0].pv, reports[0].bestMove);
    EXPECT_EQ(chess_apply_move(engine, reports[0].bestMove.c_str()), CHESS_OK);
}

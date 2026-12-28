#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>

#include "bench.hpp"
#include "engine_session.hpp"
#include "uci.hpp"

// -----------------------------------------------------------------------------
// Test 1: The node count is a fingerprint, so it repeats exactly
// -----------------------------------------------------------------------------
TEST(BenchTest, NodeCountIsRepeatable) {
    std::ostringstream first;
    std::ostringstream second;
    BenchResult a = runBench(3, first);
    BenchResult b = runBench(3, second);

    EXPECT_GT(a.nodes, 0);
    EXPECT_EQ(a.nodes, b.nodes);

    // Tools read the total from the last line
    const std::string summary = "\n" + std::to_string(a.nodes) + " nodes ";
    EXPECT_NE(first.str().find(summary), std::string::npos) << first.str();
}

// -----------------------------------------------------------------------------
// Test 2: A position's count does not depend on the positions searched before it
// -----------------------------------------------------------------------------
TEST(BenchTest, PositionsAreIndependent) {
    std::ostringstream out;
    runBench(3, out);
    std::istringstream lines(out.str());

    for (const char* fen : kBenchPositions) {
        auto fresh = std::make_unique<EngineSession>();
        ASSERT_TRUE(fresh->setPosition(fen)) << fen;

        std::string label;
        size_t number = 0;
        long long nodes = 0;
        lines >> label >> number >> label >> nodes;
        EXPECT_EQ(nodes, fresh->search(3).nodes) << fen;
    }
}

// -----------------------------------------------------------------------------
// Test 3: Every position is valid and still being played
// -----------------------------------------------------------------------------
TEST(BenchTest, PositionsArePlayable) {
    auto session = std::make_unique<EngineSession>(1);
    for (const char* fen : kBenchPositions) {
        ASSERT_TRUE(session->setPosition(fen)) << fen;
        EXPECT_FALSE(session->legalMoves().empty()) << fen;
        EXPECT_EQ(session->status(), GameStatus::ONGOING) << fen;
    }
}

// -----------------------------------------------------------------------------
// Test 4: UCI command and depth argument
// -----------------------------------------------------------------------------
TEST(BenchTest, UciCommandPrintsSummary) {
    UCI uci;
    std::ostringstream out;
    uci.processCommand("bench 1", out);

    const std::string output = out.str();
    ASSERT_FALSE(output.empty());
    const size_t lastLine = output.rfind('\n', output.size() - 2) + 1;
    std::istringstream summary(output.substr(lastLine));

    long long nodes = 0;
    long long nps = 0;
    std::string nodesLabel;
    std::string npsLabel;
    summary >> nodes >> nodesLabel >> nps >> npsLabel;

    std::ostringstream direct;
    EXPECT_EQ(nodes, runBench(1, direct).nodes) << output;  // The depth was used
    EXPECT_EQ(nodesLabel, "nodes") << output;
    EXPECT_EQ(npsLabel, "nps") << output;
}

TEST(BenchTest, InvalidDepthFallsBackToDefault) {
    EXPECT_EQ(parseBenchDepth("3"), 3);
    for (const char* text : {"", "0", "-2", "abc", "3x", "99999999999"}) {
        EXPECT_EQ(parseBenchDepth(text), kDefaultBenchDepth) << text;
    }
}

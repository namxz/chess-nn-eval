#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "move.hpp"
#include "types.hpp"
#include "uci.hpp"

// -----------------------------------------------------------------------------
// Test 1: Move to UCI String Formatting
// -----------------------------------------------------------------------------
TEST(UCITest, MoveFormatting) {
    Move quiet(Square::SQ_E2, Square::SQ_E4, MoveFlag::DOUBLE_PAWN_PUSH);
    EXPECT_EQ(UCI::moveToUci(quiet), "e2e4");

    Move knight(Square::SQ_G1, Square::SQ_F3, MoveFlag::QUIET);
    EXPECT_EQ(UCI::moveToUci(knight), "g1f3");

    Move promo(Square::SQ_E7, Square::SQ_E8, MoveFlag::PROMOTION_QUEEN);
    EXPECT_EQ(UCI::moveToUci(promo), "e7e8q");

    Move promoKnight(Square::SQ_A7, Square::SQ_B8, MoveFlag::PROMOTION_KNIGHT_CAPTURE);
    EXPECT_EQ(UCI::moveToUci(promoKnight), "a7b8n");

    EXPECT_EQ(UCI::moveToUci(Move{}), "0000"); // Null move
}

// -----------------------------------------------------------------------------
// Test 2: Handshake & Synchronization Commands ('uci', 'isready')
// -----------------------------------------------------------------------------
TEST(UCITest, HandshakeAndSync) {
    UCI uci;

    // Test 'uci' command
    std::ostringstream uciOut;
    uci.processCommand("uci", uciOut);
    std::string response = uciOut.str();

    EXPECT_NE(response.find("id name chess-nn-eval"), std::string::npos);
    EXPECT_NE(response.find("id author namxz"), std::string::npos);
    EXPECT_NE(response.find("uciok"), std::string::npos);

    // Test 'isready' command
    std::ostringstream readyOut;
    uci.processCommand("isready", readyOut);
    EXPECT_NE(readyOut.str().find("readyok"), std::string::npos);
}

// -----------------------------------------------------------------------------
// Test 3: Position Setup & Go Command
// -----------------------------------------------------------------------------
TEST(UCITest, PositionAndGo) {
    UCI uci;

    // Send: position startpos moves e2e4 e7e5
    uci.processCommand("position startpos moves e2e4 e7e5");

    // After 1. e4 e5, White's pawn is on e4, Black's on e5, side to move is White
    EXPECT_EQ(uci.board().pieceAt(Square::SQ_E4), Piece::W_PAWN);
    EXPECT_EQ(uci.board().pieceAt(Square::SQ_E5), Piece::B_PAWN);
    EXPECT_EQ(uci.board().sideToMove(), Colour::WHITE);

    // Send: go depth 1
    std::ostringstream goOut;
    uci.processCommand("go depth 1", goOut);
    std::string searchOutput = goOut.str();

    // Must return an info line and a valid bestmove
    EXPECT_NE(searchOutput.find("info depth 1"), std::string::npos);
    EXPECT_NE(searchOutput.find("bestmove "), std::string::npos);

    // The info line ends with the principal variation, which starts with the best move
    const size_t best = searchOutput.find("bestmove ");
    const std::string bestMove = searchOutput.substr(best + 9, searchOutput.find('\n', best) - best - 9);
    EXPECT_NE(searchOutput.find(" pv " + bestMove + "\n"), std::string::npos) << searchOutput;
}

// -----------------------------------------------------------------------------
// Test 4: Quit Command Terminates Event Loop
// -----------------------------------------------------------------------------
TEST(UCITest, QuitTerminatesLoop) {
    UCI uci;
    EXPECT_FALSE(uci.isQuit());

    // Simulate input stream sending "quit"
    std::istringstream in("quit\n");
    std::ostringstream out;
    uci.loop(in, out);

    EXPECT_TRUE(uci.isQuit());
}

// -----------------------------------------------------------------------------
// Time management
// -----------------------------------------------------------------------------
TEST(UCITest, ClockLimitsStayWithinTheClock) {
    SearchLimits normal = UCI::clockLimits(64, 60'000, 600);  // Budget 2400 + 450
    EXPECT_EQ(normal.softMs, 1425);
    EXPECT_EQ(normal.hardMs, 8550);

    SearchLimits increment = UCI::clockLimits(64, 3'000, 5'000);
    EXPECT_EQ(increment.hardMs, 1000);  // A third of the clock, not three budgets
    EXPECT_EQ(increment.softMs, 1000);

    for (long long remaining : {-5000LL, 0LL, 1LL, 20LL, 40LL, 100LL}) {
        SearchLimits limits = UCI::clockLimits(64, remaining, 1000);
        EXPECT_GE(limits.softMs, 1) << remaining;
        EXPECT_GE(limits.hardMs, limits.softMs) << remaining;
        EXPECT_LE(limits.hardMs, std::max(remaining - 30, 1LL)) << remaining;
    }

    constexpr long long kMax = std::numeric_limits<long long>::max();
    SearchLimits huge = UCI::clockLimits(64, kMax, kMax);
    EXPECT_GT(huge.softMs, 0);
    EXPECT_GE(huge.hardMs, huge.softMs);
}

TEST(UCITest, MoveTimeUsesTheTimeAskedFor) {
    SearchLimits limits = UCI::moveTimeLimits(64, 200);
    EXPECT_EQ(limits.hardMs, 190);
    EXPECT_EQ(limits.softMs, 190);
    EXPECT_EQ(UCI::moveTimeLimits(64, 1).hardMs, 1);
}

TEST(UCITest, GoKeepsToTheClock) {
    UCI uci;
    uci.processCommand(
        "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

    // A negative clock is still a clock: move at once rather than to a fixed depth
    for (const char* command : {"go movetime 100", "go wtime -10 btime -10"}) {
        std::ostringstream out;
        const auto start = std::chrono::steady_clock::now();
        uci.processCommand(command, out);
        const auto elapsed = std::chrono::steady_clock::now() - start;

        EXPECT_NE(out.str().find("bestmove "), std::string::npos) << command;
        EXPECT_LT(elapsed, std::chrono::milliseconds(600)) << command;
        if (std::string(command).find("wtime") != std::string::npos) {
            EXPECT_EQ(out.str().find("info depth 4 "), std::string::npos) << out.str();
        } else {
            EXPECT_GE(elapsed, std::chrono::milliseconds(90)) << out.str();
        }
    }
}

// -----------------------------------------------------------------------------
// Hash option
// -----------------------------------------------------------------------------
TEST(UCITest, AnnouncesHashOption) {
    UCI uci;
    std::ostringstream out;
    uci.processCommand("uci", out);
    EXPECT_NE(out.str().find("option name Hash type spin default 16 min 1 max 1024\n"),
              std::string::npos)
        << out.str();
}

TEST(UCITest, SetOptionResizesHash) {
    UCI uci;
    const size_t initial = uci.hashEntries();

    uci.processCommand("setoption name Hash value 1");
    const size_t small = uci.hashEntries();
    EXPECT_LT(small, initial);

    uci.processCommand("setoption name hASH value 4");
    EXPECT_EQ(uci.hashEntries(), small * 4);

    for (const char* ignored :
         {"setoption name Hash value abc", "setoption name Hash value 8x",
          "setoption name Hash value", "setoption name Hash", "setoption",
          "setoption name Threads value 8", "setoption name Hash value 99999999999999999999"}) {
        uci.processCommand(ignored);
        EXPECT_EQ(uci.hashEntries(), small * 4) << ignored;
    }

    for (const char* low : {"setoption name Hash value 0", "setoption name Hash value -3"}) {
        uci.processCommand("setoption name Hash value 4");
        uci.processCommand(low);
        EXPECT_EQ(uci.hashEntries(), small) << low;
    }
}

// -----------------------------------------------------------------------------
// Protocol details
// -----------------------------------------------------------------------------
namespace {

std::string run(UCI& uci, const std::string& command) {
    std::ostringstream out;
    uci.processCommand(command, out);
    return out.str();
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

// Bare kings: every move is an instant draw, so any depth is quick
constexpr const char* kBareKings = "position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1";

}  // namespace

TEST(UCITest, ReportsMateInMoves) {
    UCI uci;
    run(uci, "position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    std::string out = run(uci, "go depth 3");
    EXPECT_TRUE(has(out, " score mate 1 ")) << out;

    run(uci, "position fen 7k/R7/8/8/8/8/8/1R5K b - - 0 1");
    out = run(uci, "go depth 2");
    EXPECT_TRUE(has(out, " score mate -1 ")) << out;
}

TEST(UCITest, GivenDepthAndNodesAreHonoured) {
    UCI uci;
    run(uci, kBareKings);
    std::string out = run(uci, "go depth 64");
    EXPECT_TRUE(has(out, "info depth 64 ")) << out;
    out = run(uci, "go infinite");
    EXPECT_TRUE(has(out, "info depth 4 ")) << out;

    run(uci, "position startpos");
    out = run(uci, "go nodes 30000");
    EXPECT_TRUE(has(out, " nodes 30000 ")) << out;
}

TEST(UCITest, BadDepthStillGivesAMove) {
    UCI uci;
    for (const char* command : {"go depth 0", "go depth -3", "go depth x"}) {
        const std::string out = run(uci, command);
        EXPECT_TRUE(has(out, "info depth 1 ")) << command << '\n' << out;
        EXPECT_FALSE(has(out, "bestmove 0000")) << command;
    }
    run(uci, "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    EXPECT_TRUE(has(run(uci, "go depth 1"), "bestmove 0000"));
}

TEST(UCITest, StopsAtTheFirstIllegalMove) {
    UCI uci;
    const std::string out = run(uci, "position startpos moves e2e4 e2e4 e7e5");
    EXPECT_EQ(out, "info string illegal move e2e4\n");
    EXPECT_EQ(uci.board().pieceAt(Square::SQ_E7), Piece::B_PAWN);
}

TEST(UCITest, ReportsAnInvalidFen) {
    UCI uci;
    run(uci, "position startpos moves e2e4");
    const std::string before = uci.board().toFen();
    const std::string out = run(uci, "position fen nonsense moves e7e5");
    EXPECT_TRUE(has(out, "info string invalid fen")) << out;
    EXPECT_EQ(uci.board().toFen(), before);
}

TEST(UCITest, HugeClockDoesNotOverflow) {
    UCI uci;
    run(uci, kBareKings);
    const std::string out = run(uci,
                                "go wtime 9223372036854775807 btime 9223372036854775807 "
                                "winc 9223372036854775807 binc 9223372036854775807");
    EXPECT_TRUE(has(out, "info depth 64 ")) << out;  // No limit wrapped around to "now"
}

// -----------------------------------------------------------------------------
// EvalFile option and eval command
// -----------------------------------------------------------------------------
TEST(UCITest, EvalFileLoadsAndKeepsTheOldNetworkOnFailure) {
    const std::string good = "test eval file.bin";  // Paths may contain spaces
    const std::string bad = "test_eval_bad.bin";
    {
        std::vector<char> bytes(NN::WEIGHTS_FILE_SIZE, 0);
        const uint32_t header[2] = {NN::MAGIC_HEADER, NN::WEIGHTS_VERSION};
        const float bias = 42.0f;
        std::memcpy(bytes.data(), header, sizeof(header));
        std::memcpy(bytes.data() + bytes.size() - sizeof(bias), &bias, sizeof(bias));
        std::ofstream(good, std::ios::binary).write(bytes.data(), bytes.size());
        std::ofstream(bad, std::ios::binary).write(bytes.data(), bytes.size() - 1);
    }

    UCI uci;
    auto run = [&uci](const std::string& command) {
        std::ostringstream out;
        uci.processCommand(command, out);
        return out.str();
    };
    EXPECT_NE(run("uci").find("option name EvalFile type string default weights.bin\n"),
              std::string::npos);

    // Classical evaluation, side to move's view: White is a queen up
    run("position fen 4k3/8/8/8/8/8/8/3QK3 b - - 0 1");
    const std::string classical = run("eval");
    EXPECT_EQ(classical.rfind("eval -", 0), 0u) << classical;
    EXPECT_NE(run("setoption name EvalFile value no_such_file.bin").find("info string "),
              std::string::npos);
    EXPECT_EQ(run("eval"), classical);

    EXPECT_EQ(run("setoption name evalFILE value " + good + " "), "");
    EXPECT_EQ(run("eval"), "eval 42\n");

    for (const std::string& path : {bad, std::string("no_such_file.bin"), std::string(),
                                    std::string(".")}) {  // A directory opens, but reading throws
        EXPECT_NE(run("setoption name EvalFile value " + path).find("info string "),
                  std::string::npos)
            << path;
        EXPECT_EQ(run("eval"), "eval 42\n") << path;
    }

    std::filesystem::remove(good);
    std::filesystem::remove(bad);
}

TEST(UCITest, AnEmptyClockIsCountedInNodes) {
    EXPECT_GT(UCI::clockLimits(64, 0, 100).nodes, 0);
    EXPECT_GT(UCI::clockLimits(64, -10, 0).nodes, 0);
    EXPECT_EQ(UCI::clockLimits(64, 1, 0).nodes, 0);
    EXPECT_EQ(UCI::clockLimits(64, 60'000, 0).nodes, 0);
}

// The soft limit follows the search, but never past the hard limit of the clock
TEST(UCITest, ScaledSoftLimitStaysWithinTheHardLimit) {
    for (long long remaining : {-5LL, 0LL, 1LL, 31LL, 100LL, 3'000LL, 10'000LL, 600'000LL,
                                std::numeric_limits<long long>::max()}) {
        for (long long increment : {0LL, 100LL, 5'000LL}) {
            const SearchLimits limits = UCI::clockLimits(64, remaining, increment);
            for (int stable : {0, 2, 4, 60}) {
                for (double share : {0.0, 0.5, 1.0}) {
                    for (int drop : {-500, 0, 50, 100'000}) {
                        const long long soft = Search::scaledSoftLimit(
                            limits.softMs, limits.hardMs, stable, share, drop);
                        ASSERT_GE(soft, 1) << remaining;
                        ASSERT_LE(soft, limits.hardMs) << remaining;
                        ASSERT_LE(soft, std::max(remaining / 3, 1LL)) << remaining;
                    }
                }
            }
        }
    }
}

TEST(UCITest, SoftLimitGrowsWithDoubtAndShrinksWhenSettled) {
    const auto soft = [](int stable, double share, int drop) {
        return Search::scaledSoftLimit(1000, 100'000, stable, share, drop);
    };
    EXPECT_GT(soft(0, 0.5, 0), soft(4, 0.5, 0));
    EXPECT_GT(soft(2, 0.2, 0), soft(2, 0.9, 0));
    EXPECT_GT(soft(2, 0.5, 80), soft(2, 0.5, 0));
    EXPECT_LT(soft(4, 1.0, 0), 1000);
    EXPECT_EQ(Search::scaledSoftLimit(500, 500, 4, 1.0, 0), 500);  // movetime
    EXPECT_EQ(Search::scaledSoftLimit(0, 0, 0, 0.0, 0), 0);        // Untimed
}

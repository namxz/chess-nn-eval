#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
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

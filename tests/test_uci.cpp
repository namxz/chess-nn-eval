#include <gtest/gtest.h>

#include <sstream>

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
    EXPECT_NE(response.find("id author namxs-dev"), std::string::npos);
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

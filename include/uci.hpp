#pragma once

#include <iostream>
#include <string>

#include "board.hpp"
#include "move.hpp"
#include "network.hpp"
#include "search.hpp"
#include "tt.hpp"

// =============================================================================
// UCI Protocol Engine
// Handles bidirectional communication between Chess GUIs and engine components
// =============================================================================

class UCI {
public:
    UCI();

    // Main event loop reading commands from 'in' and writing responses to 'out'
    void loop(std::istream& in = std::cin, std::ostream& out = std::cout);

    // Parses a single command line (exposed for unit testing)
    void processCommand(const std::string& line, std::ostream& out = std::cout);

    // Utility: converts a Move to UCI string notation (e.g. "e2e4", "e7e8q")
    static std::string moveToUci(Move m);

    // Utility: parses a UCI string into a legal Move on the current board
    Move parseMove(const std::string& moveStr) const;
    
    // Getter for game history
    const std::vector<Key>& gameHistory() const { return gameHistory_; }

    const Board& board() const { return board_; }
    bool isQuit() const { return quit_; }

private:
    Board board_;
    TranspositionTable tt_{16}; // 16 MB Transposition Table
    NN::Network nn_;
    Search search_{tt_, &nn_};
    std::vector<Key> gameHistory_{};
    bool quit_{false};

    void handlePosition(const std::string& args);
    void handleGo(const std::string& args, std::ostream& out);
};

#pragma once

#include <iostream>
#include <string>
#include <vector>

#include "engine_session.hpp"

// =============================================================================
// UCI Protocol Engine
// Thin text adapter between Chess GUIs and an EngineSession
// =============================================================================

class UCI {
public:
    UCI();

    // Main event loop reading commands from 'in' and writing responses to 'out'
    void loop(std::istream& in = std::cin, std::ostream& out = std::cout);

    // Parses a single command line (exposed for unit testing)
    void processCommand(const std::string& line, std::ostream& out = std::cout);

    // Utility: converts a Move to UCI string notation (e.g. "e2e4", "e7e8q")
    static std::string moveToUci(Move m) { return EngineSession::moveToUci(m); }

    // Utility: parses a UCI string into a legal Move on the current board
    Move parseMove(const std::string& moveStr) const { return session_.parseMove(moveStr); }

    // Time limits for a game clock and for 'go movetime', in milliseconds
    static SearchLimits clockLimits(int depth, long long remainingMs, long long incrementMs);
    static SearchLimits moveTimeLimits(int depth, long long moveTimeMs);

    size_t hashEntries() const { return session_.hashEntries(); }

    // Getter for game history
    const std::vector<Key>& gameHistory() const { return session_.gameHistory(); }

    const Board& board() const { return session_.board(); }
    bool isQuit() const { return quit_; }

private:
    EngineSession session_;
    bool quit_{false};

    void handleSetOption(const std::string& args, std::ostream& out);
    void handlePosition(const std::string& args, std::ostream& out);
    void handleGo(const std::string& args, std::ostream& out);
};

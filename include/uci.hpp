#pragma once

#include <atomic>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine_session.hpp"
#include "search_pool.hpp"

// =============================================================================
// UCI Protocol Engine
// Thin text adapter between Chess GUIs and an EngineSession
// =============================================================================

class UCI {
public:
    UCI();
    ~UCI() { stopSearch(); }

    // Main event loop reading commands from 'in' and writing responses to 'out'. Searches
    // run on a second thread, so that it keeps reading
    void loop(std::istream& in = std::cin, std::ostream& out = std::cout);

    // Runs a single command line to its end (exposed for unit testing). A search runs on
    // the calling thread, so nothing can stop it: 'infinite' and 'ponder' are ignored
    void processCommand(const std::string& line, std::ostream& out = std::cout);

    // Utility: converts a Move to UCI string notation (e.g. "e2e4", "e7e8q")
    static std::string moveToUci(Move m) { return EngineSession::moveToUci(m); }

    // Utility: parses a UCI string into a legal Move on the current board
    Move parseMove(const std::string& moveStr) const { return session_.parseMove(moveStr); }

    // Time limits for a game clock and for 'go movetime', in milliseconds
    static SearchLimits clockLimits(int depth, long long remainingMs, long long incrementMs);
    static SearchLimits moveTimeLimits(int depth, long long moveTimeMs);

    size_t hashEntries() const { return session_.hashEntries(); }
    int threads() const { return pool_.threads(); }

    // Getter for game history
    const std::vector<Key>& gameHistory() const { return session_.gameHistory(); }

    const Board& board() const { return session_.board(); }
    bool isQuit() const { return quit_; }

private:
    EngineSession session_;
    SearchPool pool_{session_};  // The helper threads of 'Threads'
    bool quit_{false};

    // The search thread of loop(). session_ belongs to it until it is joined
    std::thread worker_{};
    std::atomic<bool> stop_{false};
    std::atomic<bool> ponder_{false};
    std::atomic<bool> release_{false};  // The bestmove may be printed
    bool infinite_{false};              // What the last 'go' asked for
    bool clocked_{false};
    bool limited_{false};  // It ends by itself
    std::mutex outMutex_{};  // Both threads write

    void dispatch(const std::string& line, std::ostream& out, bool threaded);
    void send(std::ostream& out, const std::string& text);
    void search(const SearchLimits& limits, std::ostream& out);
    void releaseBestMove();
    void stopSearch();  // Stops, waits for the bestmove and joins; harmless when idle

    void handleSetOption(const std::string& args, std::ostream& out);
    void handlePosition(const std::string& args, std::ostream& out);
    void handleGo(const std::string& args, std::ostream& out, bool threaded);
};

#include "../include/uci.hpp"

#include <memory>
#include <sstream>

#include "../include/bench.hpp"

// =============================================================================
// Constructor: Engine startup
// =============================================================================

UCI::UCI() {
    // Attempt to load neural network weights if available in current directory
    // (on the heap: a network is too large for the stack)
    auto network = std::make_unique<NN::Network>();
    if (network->load("weights.bin")) session_.setNetwork(*network);
}

// =============================================================================
// handlePosition: Sets up board from startpos or FEN, then plays move sequence
// Format 1: position startpos [moves e2e4 e7e5 ...]
// Format 2: position fen <fen_string> [moves ...]
// =============================================================================

void UCI::handlePosition(const std::string& args) {
    std::istringstream stream(args);
    std::string token;
    stream >> token;

    if (token == "startpos") {
        session_.setPosition(STARTING_FEN);
        stream >> token;  // Might be "moves" or EOF
    } else if (token == "fen") {
        std::string fen;
        while (stream >> token && token != "moves") {
            if (!fen.empty()) fen += " ";
            fen += token;
        }
        if (!session_.setPosition(fen)) return;  // Malformed: keep the current position
    }

    // Play move sequence if "moves" was provided
    if (token == "moves") {
        std::string moveStr;
        while (stream >> moveStr) {
            session_.applyMove(moveStr);  // Illegal moves are skipped
        }
    }
}

// =============================================================================
// handleGo: Parses search constraints and outputs the best move
// Format: go [depth <N>] [movetime <ms>] [wtime <ms>] [btime <ms>] [winc <ms>] [binc <ms>]
// =============================================================================

void UCI::handleGo(const std::string& args, std::ostream& out) {
    std::istringstream stream(args);
    std::string token;

    int depth = 64; // Max depth ceiling (search will be stopped by time limit)
    int movetime = 0;
    int wtime = 0;
    int btime = 0;
    int winc = 0;
    int binc = 0;

    while (stream >> token) {
        if (token == "depth") {
            stream >> depth;
        } else if (token == "movetime") {
            stream >> movetime;
        } else if (token == "wtime") {
            stream >> wtime;
        } else if (token == "btime") {
            stream >> btime;
        } else if (token == "winc") {
            stream >> winc;
        } else if (token == "binc") {
            stream >> binc;
        }
    }

    long long timeLimitMs = 0;

    if (movetime > 0) {
        timeLimitMs = movetime;
    } else if (wtime > 0 || btime > 0) {
        // Tournament time management:
        // Budget = (remaining time / 25) + 3/4 of increment
        int myTime = (board().sideToMove() == Colour::WHITE) ? wtime : btime;
        int myInc  = (board().sideToMove() == Colour::WHITE) ? winc  : binc;

        timeLimitMs = (myTime / 25) + (myInc * 3 / 4);

        // Emergency buffer: never use more than 80% of remaining time on a single move
        if (timeLimitMs > (myTime * 8 / 10)) {
            timeLimitMs = (myTime * 8 / 10);
        }
        if (timeLimitMs < 10) {
            timeLimitMs = 10; // Minimum 10ms
        }
    } else if (depth == 64) {
        // Default snappy move if neither depth nor time control is provided
        depth = 4;
    }

    SearchInfo info = session_.search(depth, timeLimitMs);

    // Print UCI info output
    out << "info depth " << info.depth << " score cp " << info.score << " nodes " << info.nodes;
    if (!info.pv.empty()) {
        out << " pv";
        for (const Move& m : info.pv) out << ' ' << moveToUci(m);
    }
    out << "\n";

    // Output best move to GUI
    out << "bestmove " << moveToUci(info.bestMove) << "\n" << std::flush;
}

// =============================================================================
// processCommand: Dispatches a single UCI command line
// =============================================================================

void UCI::processCommand(const std::string& line, std::ostream& out) {
    std::istringstream stream(line);
    std::string cmd;
    stream >> cmd;

    if (cmd == "uci") {
        out << "id name chess-nn-eval\n";
        out << "id author namxz\n";
        out << "uciok\n" << std::flush;
    } else if (cmd == "isready") {
        out << "readyok\n" << std::flush;
    } else if (cmd == "ucinewgame") {
        session_.newGame();
    } else if (cmd == "setoption") {
        // Ignored: engine currently uses default configuration
    } else if (cmd == "position") {
        std::string rest;
        std::getline(stream, rest);
        handlePosition(rest);
    } else if (cmd == "go") {
        std::string rest;
        std::getline(stream, rest);
        handleGo(rest, out);
    } else if (cmd == "bench") {
        std::string depth;
        stream >> depth;
        runBench(parseBenchDepth(depth), out);
    } else if (cmd == "quit") {
        quit_ = true;
    }
}

// =============================================================================
// loop: Continuous listener loop for stdin / input streams
// =============================================================================

void UCI::loop(std::istream& in, std::ostream& out) {
    std::string line;
    while (!quit_ && std::getline(in, line)) {
        if (line.empty()) continue;
        processCommand(line, out);
        out << std::flush;
    }
}

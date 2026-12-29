#include "../include/uci.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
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
// Time management
// =============================================================================

SearchLimits UCI::clockLimits(int depth, long long remainingMs, long long incrementMs) {
    constexpr long long kReserveMs = 30;            // Lost to GUI and pipe latency
    constexpr long long kCeilingMs = 1'000'000'000'000;  // Keeps the arithmetic in range
    constexpr long long kEmptyClockNodes = 64;           // Little more than one ply
    long long remaining = std::clamp(remainingMs, 0LL, kCeilingMs);
    long long increment = std::clamp(incrementMs, 0LL, kCeilingMs);

    // Budget = (remaining time / 25) + 3/4 of increment. A hard position may take up to
    // three budgets, but never more than a third of the clock or into the reserve
    long long budget = remaining / 25 + increment * 3 / 4;
    long long hard = std::max(std::min({budget * 3, remaining / 3, remaining - kReserveMs}), 1LL);
    long long soft = std::clamp(budget / 2, 1LL, hard);
    // An empty clock means moving at once. Count nodes: a millisecond is too coarse, and
    // with a warm cache several plies fit into it
    const long long nodes = remaining == 0 ? kEmptyClockNodes : 0;
    return {depth, soft, hard, nodes};
}

SearchLimits UCI::moveTimeLimits(int depth, long long moveTimeMs) {
    constexpr long long kReserveMs = 10;
    long long limit = std::max(moveTimeMs, kReserveMs + 1) - kReserveMs;
    return {depth, limit, limit};  // The time was asked for, so use all of it
}

// =============================================================================
// handleSetOption: setoption name <id> value <x>. 'Hash' and 'EvalFile' are supported
// =============================================================================

void UCI::handleSetOption(const std::string& args, std::ostream& out) {
    std::istringstream stream(args);
    std::string token, name, value;
    stream >> token;
    if (token != "name") return;
    while (stream >> token && token != "value") {
        for (char& c : token) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        name += name.empty() ? token : " " + token;
    }

    if (name == "evalfile") {
        std::getline(stream >> std::ws, value);  // A path may contain spaces
        value.erase(value.find_last_not_of(" \t\r") + 1);
        auto network = std::make_unique<NN::Network>();
        if (network->load(value)) {
            session_.setNetwork(*network);
        } else {
            out << "info string could not load EvalFile '" << value
                << "', keeping the current evaluation\n";
        }
        return;
    }

    if (name != "hash") return;
    stream >> value;

    long long mb = 0;
    const char* end = value.data() + value.size();
    auto [parsed, error] = std::from_chars(value.data(), end, mb);
    if (error != std::errc{} || parsed != end) return;  // Invalid: keep the current size

    mb = std::clamp(mb, 0LL, static_cast<long long>(EngineSession::kMaxHashMb));
    session_.setHashSize(static_cast<size_t>(mb));  // On failure the old table stays
}

// =============================================================================
// handlePosition: Sets up board from startpos or FEN, then plays move sequence
// Format 1: position startpos [moves e2e4 e7e5 ...]
// Format 2: position fen <fen_string> [moves ...]
// =============================================================================

void UCI::handlePosition(const std::string& args, std::ostream& out) {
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
        if (!session_.setPosition(fen)) {  // Malformed: keep the current position
            out << "info string invalid fen " << fen << "\n";
            return;
        }
    }

    // Play move sequence if "moves" was provided
    if (token == "moves") {
        std::string moveStr;
        while (stream >> moveStr) {
            // Later moves were meant for another position, so stop at a bad one
            if (!session_.applyMove(moveStr)) {
                out << "info string illegal move " << moveStr << "\n";
                break;
            }
        }
    }
}

// =============================================================================
// handleGo: Parses search constraints and outputs the best move
// Format: go [depth <N>] [nodes <N>] [movetime <ms>] [wtime <ms>] [btime <ms>] [winc <ms>] [binc <ms>]
// =============================================================================

void UCI::handleGo(const std::string& args, std::ostream& out) {
    std::istringstream stream(args);
    std::string token;

    int depth = 64; // Max depth ceiling (search will be stopped by time limit)
    bool hasDepth = false;
    long long nodes = 0;
    long long movetime = 0;
    long long wtime = 0;
    long long btime = 0;
    long long winc = 0;
    long long binc = 0;
    bool hasClock = false;  // A clock at or below zero still counts as one

    while (stream >> token) {
        if (token == "depth") {
            hasDepth = true;
            if (!(stream >> depth)) stream.clear();  // Reads 0; go on with the rest
            depth = std::clamp(depth, 1, 64);
        } else if (token == "nodes") {
            stream >> nodes;
        } else if (token == "movetime") {
            stream >> movetime;
        } else if (token == "wtime") {
            stream >> wtime;
            hasClock = true;
        } else if (token == "btime") {
            stream >> btime;
            hasClock = true;
        } else if (token == "winc") {
            stream >> winc;
        } else if (token == "binc") {
            stream >> binc;
        }
    }

    SearchLimits limits{depth, 0, 0};

    if (movetime > 0) {
        limits = moveTimeLimits(depth, movetime);
    } else if (hasClock) {
        bool white = board().sideToMove() == Colour::WHITE;
        limits = clockLimits(depth, white ? wtime : btime, white ? winc : binc);
    } else if (!hasDepth && nodes <= 0) {
        // Default snappy move if no limit is provided. Also for 'go infinite': there is
        // no 'stop', so the search has to end by itself
        limits.depth = 4;
    }
    if (nodes > 0) limits.nodes = nodes;

    SearchInfo info = session_.search(limits);

    // Print UCI info output
    out << "info depth " << info.depth << " score ";
    if (Score::isMateScore(info.score)) {
        out << "mate " << Score::mateInMoves(info.score);
    } else {
        out << "cp " << info.score;
    }
    if (info.lowerBound) out << " lowerbound";
    out << " nodes " << info.nodes;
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
        out << "option name Hash type spin default " << EngineSession::kDefaultHashMb << " min "
            << EngineSession::kMinHashMb << " max " << EngineSession::kMaxHashMb << "\n";
        out << "option name EvalFile type string default weights.bin\n";
        out << "uciok\n" << std::flush;
    } else if (cmd == "isready") {
        out << "readyok\n" << std::flush;
    } else if (cmd == "ucinewgame") {
        session_.newGame();
    } else if (cmd == "setoption") {
        std::string rest;
        std::getline(stream, rest);
        handleSetOption(rest, out);
    } else if (cmd == "position") {
        std::string rest;
        std::getline(stream, rest);
        handlePosition(rest, out);
    } else if (cmd == "go") {
        std::string rest;
        std::getline(stream, rest);
        handleGo(rest, out);
    } else if (cmd == "eval") {
        out << "eval " << session_.evaluate() << "\n";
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

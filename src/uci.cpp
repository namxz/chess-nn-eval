#include "../include/uci.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <memory>
#include <sstream>

#include "../include/bench.hpp"

// =============================================================================
// Constructor: Engine startup
// =============================================================================

UCI::UCI() {
    // Attempt to load neural network weights if available in current directory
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
// handleSetOption: setoption name <id> value <x>. 'Hash', 'Threads' and 'EvalFile' are supported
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
            pool_.clear();  // What they learnt belongs to the old evaluation
        } else {
            send(out, "info string could not load EvalFile '" + value +
                          "', keeping the current evaluation\n");
        }
        return;
    }

    if (name != "hash" && name != "threads") return;
    stream >> value;

    long long number = 0;
    const char* end = value.data() + value.size();
    auto [parsed, error] = std::from_chars(value.data(), end, number);
    if (error != std::errc{} || parsed != end) return;  // Invalid: keep the current setting

    if (name == "threads") {
        const int wanted = static_cast<int>(
            std::clamp(number, 1LL, static_cast<long long>(SearchPool::kMaxThreads)));
        pool_.setThreads(wanted);
        if (pool_.threads() < wanted) {
            send(out, "info string not enough memory, using " +
                          std::to_string(pool_.threads()) + " threads\n");
        }
        return;
    }
    number = std::clamp(number, 0LL, static_cast<long long>(EngineSession::kMaxHashMb));
    session_.setHashSize(static_cast<size_t>(number));  // On failure the old table stays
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
            send(out, "info string invalid fen " + fen + "\n");
            return;
        }
    }

    // Play move sequence if "moves" was provided
    if (token == "moves") {
        std::string moveStr;
        while (stream >> moveStr) {
            // Later moves were meant for another position, so stop at a bad one
            if (!session_.applyMove(moveStr)) {
                send(out, "info string illegal move " + moveStr + "\n");
                break;
            }
        }
    }
}

// =============================================================================
// handleGo: Parses search constraints and outputs the best move
// Format: go [ponder] [infinite] [depth <N>] [nodes <N>] [movetime <ms>] [wtime <ms>]
//            [btime <ms>] [winc <ms>] [binc <ms>]
// =============================================================================

void UCI::handleGo(const std::string& args, std::ostream& out, bool threaded) {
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
    bool infinite = false;
    bool ponder = false;

    while (stream >> token) {
        if (token == "depth") {
            hasDepth = true;
            if (!(stream >> depth)) stream.clear();  // Reads 0; go on with the rest
            depth = std::clamp(depth, 1, 64);
        } else if (token == "infinite") {
            infinite = true;
        } else if (token == "ponder") {
            ponder = true;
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

    if (!threaded) infinite = ponder = false;  // Nothing could end them
    if (infinite) {
        // Only 'stop' ends it, so no clock applies
    } else if (movetime > 0) {
        limits = moveTimeLimits(depth, movetime);
    } else if (hasClock) {
        bool white = board().sideToMove() == Colour::WHITE;
        limits = clockLimits(depth, white ? wtime : btime, white ? winc : binc);
    } else if (!hasDepth && nodes <= 0 && !ponder) {
        limits.depth = 4;  // Default snappy move if no limit is provided
    }
    if (nodes > 0) limits.nodes = nodes;

    if (!threaded) {
        search(limits, out);
        return;
    }
    infinite_ = infinite;
    clocked_ = hasClock && movetime <= 0;
    limited_ = hasClock || hasDepth || movetime > 0 || nodes > 0;
    stop_ = false;
    ponder_ = ponder;
    release_ = !infinite && !ponder;
    limits.stop = &stop_;
    if (ponder) limits.ponder = &ponder_;
    worker_ = std::thread([this, limits, &out] { search(limits, out); });
}

// =============================================================================
// search: Runs on the worker thread under loop(), else on the caller's
// =============================================================================

namespace {

std::string infoLine(const SearchInfo& info, long long ms) {
    std::ostringstream line;
    line << "info depth " << info.depth << " score ";
    if (Score::isMateScore(info.score)) {
        line << "mate " << Score::mateInMoves(info.score);
    } else {
        line << "cp " << info.score;
    }
    if (info.lowerBound) line << " lowerbound";
    line << " nodes " << info.nodes << " nps " << info.nodes * 1000 / std::max(ms, 1LL)
         << " time " << ms;
    if (!info.pv.empty()) {
        line << " pv";
        for (const Move& m : info.pv) line << ' ' << EngineSession::moveToUci(m);
    }
    line << "\n";
    return line.str();
}

}  // namespace

void UCI::search(const SearchLimits& limits, std::ostream& out) {
    const auto start = std::chrono::steady_clock::now();
    long long reportedNodes = -1;
    auto report = [&](const SearchInfo& info) {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        send(out, infoLine(info, std::chrono::duration_cast<std::chrono::milliseconds>(elapsed)
                                     .count()));
        reportedNodes = info.nodes;
    };

    const SearchInfo info = pool_.search(limits, report);
    // The last info line must describe the result, also after an abandoned depth
    if (info.nodes != reportedNodes) report(info);

    // 'go infinite' and 'go ponder' hold the move back until told otherwise
    if (limits.stop) release_.wait(false);

    std::string best = "bestmove " + moveToUci(info.bestMove);
    if (info.pv.size() > 1) best += " ponder " + moveToUci(info.pv[1]);
    send(out, best + "\n");
}

void UCI::send(std::ostream& out, const std::string& text) {
    std::scoped_lock lock(outMutex_);
    out << text << std::flush;
}

void UCI::releaseBestMove() {
    release_ = true;
    release_.notify_all();
}

void UCI::stopSearch() {
    stop_ = true;
    releaseBestMove();
    if (worker_.joinable()) worker_.join();
}

// =============================================================================
// processCommand / dispatch: Handles a single UCI command line
// =============================================================================

void UCI::processCommand(const std::string& line, std::ostream& out) {
    dispatch(line, out, false);
}

void UCI::dispatch(const std::string& line, std::ostream& out, bool threaded) {
    std::istringstream stream(line);
    std::string cmd;
    stream >> cmd;

    // These use the session, so a running search has to give it up first
    for (const char* needsSession :
         {"ucinewgame", "setoption", "position", "go", "eval", "bench"}) {
        if (cmd == needsSession) stopSearch();
    }

    if (cmd == "uci") {
        std::ostringstream reply;
        reply << "id name chess-nn-eval\n";
        reply << "id author namxz\n";
        reply << "option name Hash type spin default " << EngineSession::kDefaultHashMb << " min "
              << EngineSession::kMinHashMb << " max " << EngineSession::kMaxHashMb << "\n";
        reply << "option name Threads type spin default 1 min 1 max " << SearchPool::kMaxThreads
              << "\n";
        reply << "option name EvalFile type string default weights.bin\n";
        reply << "option name Ponder type check default false\n";
        reply << "uciok\n";
        send(out, reply.str());
    } else if (cmd == "isready") {
        send(out, "readyok\n");
    } else if (cmd == "stop") {
        stopSearch();
    } else if (cmd == "ponderhit") {
        ponder_ = false;
        if (infinite_) return;
        if (limited_) {
            releaseBestMove();
        } else {
            stopSearch();  // 'go ponder' alone has no limit that could end it now
        }
    } else if (cmd == "ucinewgame") {
        session_.newGame();
        pool_.clear();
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
        handleGo(rest, out, threaded);
    } else if (cmd == "eval") {
        send(out, "eval " + std::to_string(session_.evaluate()) + "\n");
    } else if (cmd == "bench") {
        std::string depth;
        stream >> depth;
        runBench(parseBenchDepth(depth), out);
        out << std::flush;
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
        dispatch(line, out, true);
    }

    // A search with limits of its own finishes, so that piping "go depth N, quit" works.
    // 'quit' during a game must not wait out the clock; 'stop' first is always prompt
    if (infinite_ || ponder_ || (quit_ && clocked_)) stopSearch();
    if (worker_.joinable()) worker_.join();
}

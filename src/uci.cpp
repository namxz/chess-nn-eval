#include "../include/uci.hpp"

#include <sstream>

#include "../include/movegen.hpp"
#include "../include/zobrist.hpp"

// =============================================================================
// Constructor: Engine startup & precomputation
// =============================================================================

UCI::UCI() {
    initAttackTables();
    Zobrist::initKeys();
    board_.setStartingPosition();

    // Attempt to load neural network weights if available in current directory
    nn_.load("weights.bin");
}

// =============================================================================
// moveToUci: Converts internal 16-bit Move to algebraic string (e.g. "e2e4")
// =============================================================================

std::string UCI::moveToUci(Move m) {
    if (m.isNull()) return "0000";

    Square from = m.from();
    Square to = m.to();

    std::string s;
    s += static_cast<char>('a' + fileOf(from));
    s += static_cast<char>('1' + rankOf(from));
    s += static_cast<char>('a' + fileOf(to));
    s += static_cast<char>('1' + rankOf(to));

    if (m.isPromotion()) {
        switch (m.promotionPieceType()) {
            case PieceType::KNIGHT:
                s += 'n';
                break;
            case PieceType::BISHOP:
                s += 'b';
                break;
            case PieceType::ROOK:
                s += 'r';
                break;
            case PieceType::QUEEN:
                s += 'q';
                break;
            default:
                break;
        }
    }

    return s;
}

// =============================================================================
// parseMove: Matches incoming UCI string against current legal moves
// =============================================================================

Move UCI::parseMove(const std::string& moveStr) const {
    MoveList legalMoves;
    generateLegalMoves(board_, legalMoves);

    for (size_t i = 0; i < legalMoves.size(); ++i) {
        if (moveToUci(legalMoves[i]) == moveStr) {
            return legalMoves[i];
        }
    }

    return Move{};  // Null move if invalid or illegal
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
        board_.setStartingPosition();
        stream >> token;  // Might be "moves" or EOF
    } else if (token == "fen") {
        std::string fen;
        while (stream >> token && token != "moves") {
            if (!fen.empty()) fen += " ";
            fen += token;
        }
        board_.setFen(fen);
    }

    // Play move sequence if "moves" was provided
    if (token == "moves") {
        std::string moveStr;
        while (stream >> moveStr) {
            Move m = parseMove(moveStr);
            if (!m.isNull()) {
                board_.makeMove(m);
            }
        }
    }
}

// =============================================================================
// handleGo: Parses search constraints and outputs the best move
// Format: go [depth <N>] [movetime <ms>]
// =============================================================================

void UCI::handleGo(const std::string& args, std::ostream& out) {
    std::istringstream stream(args);
    std::string token;

    int depth = 6;  // Default search depth

    while (stream >> token) {
        if (token == "depth") {
            stream >> depth;
        } else if (token == "movetime") {
            // For simple search without a clock timer, allocate depth based on time
            int movetimeMs = 1000;
            stream >> movetimeMs;
            depth = (movetimeMs < 500) ? 4 : 6;
        }
    }

    SearchInfo info = search_.think(board_, depth);

    // Print UCI info output
    out << "info depth " << info.depth << " score cp " << info.score << " nodes " << info.nodes
        << "\n";

    // Output best move to GUI
    out << "bestmove " << moveToUci(info.bestMove) << "\n";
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
        out << "id author kymahns\n";
        out << "uciok\n";
    } else if (cmd == "isready") {
        out << "readyok\n";
    } else if (cmd == "ucinewgame") {
        tt_.clear();
        board_.setStartingPosition();
    } else if (cmd == "position") {
        std::string rest;
        std::getline(stream, rest);
        handlePosition(rest);
    } else if (cmd == "go") {
        std::string rest;
        std::getline(stream, rest);
        handleGo(rest, out);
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
    }
}

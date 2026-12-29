#include "../include/engine_session.hpp"

#include <algorithm>
#include <new>

#include "../include/movegen.hpp"

// Key for threefold repetition: an en passant square only distinguishes two
// positions if the capture can legally be played. The board's key already leaves out
// squares no pawn attacks; what remains to drop is a capture that a pin forbids.
static Key repetitionKey(const Board& board) {
    Key key = board.key();
    if (board.enPassantSquare() == Square::SQ_NONE) return key;

    MoveList moves;
    generateLegalMoves(board, moves);
    bool canCapture = std::any_of(moves.begin(), moves.end(),
                                  [](Move m) { return m.flag() == MoveFlag::EN_PASSANT; });
    return canCapture ? key : key ^ board.enPassantKey();
}

// =============================================================================
// Construction & position setup
// =============================================================================

EngineSession::EngineSession(size_t ttSizeMb) : tt_(ttSizeMb) {
    initAttackTables();
    resetHistory();
}

bool EngineSession::newGame() {
    if (searching_) return false;

    tt_.clear();
    search_.clear();
    board_.setStartingPosition();
    resetHistory();
    return true;
}

bool EngineSession::setPosition(const std::string& fen) {
    if (searching_ || !board_.setFen(fen)) return false;
    resetHistory();
    return true;
}

bool EngineSession::applyMove(const std::string& uciMove) {
    if (searching_) return false;

    Move m = parseMove(uciMove);
    if (m.isNull()) return false;

    board_.makeMove(m);
    recordPosition();
    return true;
}

void EngineSession::resetHistory() {
    gameHistory_.clear();
    repetitionKeys_.clear();
    recordPosition();
}

void EngineSession::recordPosition() {
    gameHistory_.push_back(board_.key());
    repetitionKeys_.push_back(repetitionKey(board_));
}

// =============================================================================
// Queries
// =============================================================================

std::vector<std::string> EngineSession::legalMoves() const {
    MoveList moves;
    generateLegalMoves(board_, moves);

    std::vector<std::string> result;
    result.reserve(moves.size());
    for (Move m : moves) result.push_back(moveToUci(m));
    return result;
}

bool EngineSession::inCheck() const { return isInCheck(board_, board_.sideToMove()); }

GameStatus EngineSession::status() const {
    MoveList moves;
    generateLegalMoves(board_, moves);

    // Mate and stalemate end the game before any draw can be claimed
    if (moves.empty()) return inCheck() ? GameStatus::CHECKMATE : GameStatus::STALEMATE;

    auto occurrences =
        std::count(repetitionKeys_.begin(), repetitionKeys_.end(), repetitionKeys_.back());
    if (occurrences >= 3) return GameStatus::DRAW_REPETITION;
    if (board_.halfmoveClock() >= 100) return GameStatus::DRAW_FIFTY_MOVES;
    return GameStatus::ONGOING;
}

// =============================================================================
// Engine
// =============================================================================

bool EngineSession::loadWeights(const void* data, size_t size) {
    if (searching_ || nn_.loadFromMemory(data, size) != NN::LoadResult::OK) return false;

    tt_.clear();  // Cached scores came from the previous evaluator
    search_.clear();  // As did what the searches learned
    return true;
}

bool EngineSession::setNetwork(const NN::Network& network) {
    if (searching_) return false;

    nn_ = network;
    tt_.clear();  // As in loadWeights
    search_.clear();
    return true;
}

bool EngineSession::setHashSize(size_t mb) {
    if (searching_) return false;

    try {
        tt_.resize(std::clamp(mb, kMinHashMb, kMaxHashMb));
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

SearchInfo EngineSession::search(int depth, long long timeLimitMs, const DepthCallback& onDepth) {
    return search(SearchLimits::timeLimited(depth, timeLimitMs), onDepth);
}

SearchInfo EngineSession::search(const SearchLimits& limits, const DepthCallback& onDepth) {
    if (searching_) return SearchInfo{};

    // Resets the flag on every exit path, including a throwing callback
    struct SearchingGuard {
        bool& flag;
        explicit SearchingGuard(bool& f) : flag(f) { flag = true; }
        ~SearchingGuard() { flag = false; }
        SearchingGuard(const SearchingGuard&) = delete;
        SearchingGuard& operator=(const SearchingGuard&) = delete;
    } guard(searching_);

    Board root = board_;
    return search_.think(root, limits, gameHistory_, onDepth);
}

// =============================================================================
// UCI move notation
// =============================================================================

std::string EngineSession::moveToUci(Move m) {
    if (m.isNull()) return "0000";

    std::string s;
    s += static_cast<char>('a' + fileOf(m.from()));
    s += static_cast<char>('1' + rankOf(m.from()));
    s += static_cast<char>('a' + fileOf(m.to()));
    s += static_cast<char>('1' + rankOf(m.to()));

    switch (m.promotionPieceType()) {
        case PieceType::KNIGHT: s += 'n'; break;
        case PieceType::BISHOP: s += 'b'; break;
        case PieceType::ROOK:   s += 'r'; break;
        case PieceType::QUEEN:  s += 'q'; break;
        default: break;
    }
    return s;
}

Move EngineSession::parseMove(const std::string& uciMove) const {
    MoveList moves;
    generateLegalMoves(board_, moves);

    for (Move m : moves) {
        if (moveToUci(m) == uciMove) return m;
    }
    return Move{};  // Null move if invalid or illegal
}

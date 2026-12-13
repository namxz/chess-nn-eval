#include "../include/engine_api.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

#include "../include/engine_session.hpp"

struct ChessEngine {
    explicit ChessEngine(size_t ttSizeMb) : session(ttSizeMb) {}

    EngineSession session;
    std::string text{};  // Backs the last string returned to the caller
};

static_assert(static_cast<int>(GameStatus::ONGOING) == CHESS_STATUS_ONGOING);
static_assert(static_cast<int>(GameStatus::CHECKMATE) == CHESS_STATUS_CHECKMATE);
static_assert(static_cast<int>(GameStatus::STALEMATE) == CHESS_STATUS_STALEMATE);
static_assert(static_cast<int>(GameStatus::DRAW_REPETITION) == CHESS_STATUS_DRAW_REPETITION);
static_assert(static_cast<int>(GameStatus::DRAW_FIFTY_MOVES) == CHESS_STATUS_DRAW_FIFTY_MOVES);

namespace {

// Runs 'query' on the session, turning a null handle or an exception into an error code
template <typename Query>
int guarded(ChessEngine* engine, Query query) noexcept {
    if (engine == nullptr) return CHESS_ERR_NULL_HANDLE;
    try {
        return query(engine->session);
    } catch (...) {
        return CHESS_ERR_INTERNAL;
    }
}

// As above, for operations that a running search forbids
template <typename Action>
int guardedChange(ChessEngine* engine, Action action) noexcept {
    return guarded(engine, [&](EngineSession& session) -> int {
        if (session.isSearching()) return CHESS_ERR_BUSY;
        return action(session);
    });
}

template <typename Producer>
const char* guardedText(ChessEngine* engine, Producer producer) noexcept {
    if (engine == nullptr) return nullptr;
    try {
        engine->text = producer(engine->session);
        return engine->text.c_str();
    } catch (...) {
        return nullptr;
    }
}

// Moves in UCI notation, separated by single spaces
std::string joinUci(const std::vector<Move>& moves) {
    std::string joined;
    for (const Move& m : moves) {
        if (!joined.empty()) joined += ' ';
        joined += EngineSession::moveToUci(m);
    }
    return joined;
}

// Signed distance to mate in full moves, or 0 if 'score' is not a mate score
int mateInMoves(int score) {
    if (!Score::isMateScore(score)) return 0;
    int moves = (Score::MATE - std::abs(score) + 1) / 2;
    return score > 0 ? moves : -moves;
}

}  // namespace

// =============================================================================
// Lifetime
// =============================================================================

int chess_api_version(void) { return CHESS_API_VERSION; }

ChessEngine* chess_create(int tt_mb) {
    try {
        int size = std::clamp(tt_mb, CHESS_MIN_TT_MB, CHESS_MAX_TT_MB);
        return new ChessEngine(static_cast<size_t>(size));
    } catch (...) {
        return nullptr;
    }
}

void chess_destroy(ChessEngine* engine) {
    if (engine != nullptr && !engine->session.isSearching()) delete engine;
}

// =============================================================================
// Game state
// =============================================================================

int chess_new_game(ChessEngine* engine) {
    return guardedChange(engine, [](EngineSession& session) -> int {
        return session.newGame() ? CHESS_OK : CHESS_ERR_INTERNAL;
    });
}

int chess_set_fen(ChessEngine* engine, const char* fen) {
    return guardedChange(engine, [&](EngineSession& session) -> int {
        if (fen == nullptr) return CHESS_ERR_INVALID_ARGUMENT;
        return session.setPosition(fen) ? CHESS_OK : CHESS_ERR_INVALID_FEN;
    });
}

int chess_apply_move(ChessEngine* engine, const char* uci_move) {
    return guardedChange(engine, [&](EngineSession& session) -> int {
        if (uci_move == nullptr) return CHESS_ERR_INVALID_ARGUMENT;
        return session.applyMove(uci_move) ? CHESS_OK : CHESS_ERR_ILLEGAL_MOVE;
    });
}

int chess_load_weights(ChessEngine* engine, const void* data, size_t size) {
    return guardedChange(engine, [&](EngineSession& session) -> int {
        if (data == nullptr) return CHESS_ERR_INVALID_ARGUMENT;
        return session.loadWeights(data, size) ? CHESS_OK : CHESS_ERR_INVALID_WEIGHTS;
    });
}

const char* chess_fen(ChessEngine* engine) {
    return guardedText(engine, [](const EngineSession& session) { return session.fen(); });
}

const char* chess_legal_moves(ChessEngine* engine) {
    return guardedText(engine, [](const EngineSession& session) {
        std::string joined;
        for (const std::string& move : session.legalMoves()) {
            if (!joined.empty()) joined += ' ';
            joined += move;
        }
        return joined;
    });
}

int chess_status(ChessEngine* engine) {
    return guarded(engine, [](const EngineSession& session) -> int {
        return static_cast<int>(session.status());
    });
}

int chess_in_check(ChessEngine* engine) {
    return guarded(engine, [](const EngineSession& session) -> int {
        return session.inCheck() ? 1 : 0;
    });
}

// =============================================================================
// Search
// =============================================================================

int chess_search(ChessEngine* engine, int depth, int time_ms, ChessSearchCallback on_depth,
                 void* user_data) {
    return guardedChange(engine, [&](EngineSession& session) -> int {
        if (on_depth == nullptr) return CHESS_ERR_INVALID_ARGUMENT;
        if (session.legalMoves().empty()) return CHESS_ERR_GAME_OVER;

        const auto start = std::chrono::steady_clock::now();
        auto report = [&](const SearchInfo& info) {
            const std::chrono::duration<double, std::milli> elapsed =
                std::chrono::steady_clock::now() - start;
            const std::string bestMove = EngineSession::moveToUci(info.bestMove);
            const std::string pv = joinUci(info.pv);
            on_depth(user_data, info.depth, info.score, mateInMoves(info.score),
                     static_cast<double>(info.nodes), elapsed.count(), bestMove.c_str(),
                     pv.c_str());
        };
        session.search(std::clamp(depth, CHESS_MIN_DEPTH, CHESS_MAX_DEPTH), time_ms, report);
        return CHESS_OK;
    });
}

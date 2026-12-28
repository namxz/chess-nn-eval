#ifndef CHESS_ENGINE_API_H
#define CHESS_ENGINE_API_H

/* =============================================================================
 * C API over EngineSession, used by the WebAssembly build (valid C and C++).
 *
 * - Passing NULL for any pointer is safe and reported as an error.
 * - No C++ exception crosses this boundary. In WebAssembly, running out of memory
 *   aborts the module instead of returning CHESS_ERR_INTERNAL.
 * - Returned strings are owned by the handle and stay valid until the next call
 *   with that handle. They are NULL only for a NULL handle or an internal error.
 * - A handle is not thread-safe. From inside a search callback, only the query
 *   functions may be used; the others return CHESS_ERR_BUSY.
 *
 * Keep in sync: src/engine_api_exports.json and wasm/chess-engine.d.ts.
 * ========================================================================== */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CHESS_API_VERSION 2 /* 2: the search callback gained 'pv' */

/* Values outside these ranges are clamped, not rejected */
#define CHESS_MIN_TT_MB 1
#define CHESS_MAX_TT_MB 256
#define CHESS_MIN_DEPTH 1
#define CHESS_MAX_DEPTH 64

/* Every function returning int yields one of these, or a documented value >= 0 */
typedef enum ChessResult {
    CHESS_OK = 0,
    CHESS_ERR_NULL_HANDLE = -1,
    CHESS_ERR_INVALID_ARGUMENT = -2, /* NULL pointer argument */
    CHESS_ERR_INVALID_FEN = -3,
    CHESS_ERR_ILLEGAL_MOVE = -4,
    CHESS_ERR_INVALID_WEIGHTS = -5,
    CHESS_ERR_BUSY = -6,      /* Called from inside a search callback */
    CHESS_ERR_GAME_OVER = -7, /* Search requested without any legal move */
    CHESS_ERR_INTERNAL = -8   /* Out of memory or unexpected exception */
} ChessResult;

typedef enum ChessStatus {
    CHESS_STATUS_ONGOING = 0,
    CHESS_STATUS_CHECKMATE = 1, /* Side to move is mated */
    CHESS_STATUS_STALEMATE = 2,
    CHESS_STATUS_DRAW_REPETITION = 3,
    CHESS_STATUS_DRAW_FIFTY_MOVES = 4
} ChessStatus;

typedef struct ChessEngine ChessEngine;

/* Called once per completed depth, in increasing order (for depth 0 see chess_search);
 * the last call is the final result. When a limit stops a search, that call may repeat
 * the last depth with a better move that the next depth had already found, and its score
 * may then be too low. Scores are from the point of view of the SIDE TO MOVE in the
 * searched position (positive = good for it), not White's.
 *   score_cp    centipawns; meaningless when mate != 0
 *   mate        moves until mate: > 0 side to move mates, < 0 it is mated, 0 no mate
 *   nodes       positions visited so far (double: exact in JavaScript up to 2^53)
 *   elapsed_ms  time since the search started
 *   best_move   UCI notation, valid only during the callback
 *   pv          principal variation: space-separated UCI moves, legal in sequence from
 *               the searched position, starting with best_move and at most
 *               min(depth, 32) moves long ("" only if best_move fails that check, which
 *               a corrupt cache entry could cause); valid only during the callback
 *
 * The callback must not throw. A JavaScript exception unwinds WebAssembly without
 * running any C++ cleanup: the handle then returns CHESS_ERR_BUSY forever and cannot be
 * destroyed. JavaScript callers must therefore catch everything inside the callback; if
 * one does escape, discard the module (terminate the worker). */
typedef void (*ChessSearchCallback)(void* user_data, int depth, int score_cp, int mate,
                                    double nodes, double elapsed_ms, const char* best_move,
                                    const char* pv);

int chess_api_version(void);

/* Returns NULL if memory runs out. tt_mb: approximate transposition table size */
ChessEngine* chess_create(int tt_mb);

/* Accepts NULL. Has no effect until a running chess_search has returned: a call from its
 * callback is ignored, not deferred, so call it again afterwards */
void chess_destroy(ChessEngine* engine);

/* On a documented failure, these leave the game and network unchanged */
int chess_new_game(ChessEngine* engine);
int chess_set_fen(ChessEngine* engine, const char* fen);
int chess_apply_move(ChessEngine* engine, const char* uci_move);
int chess_load_weights(ChessEngine* engine, const void* data, size_t size);

const char* chess_fen(ChessEngine* engine);
const char* chess_legal_moves(ChessEngine* engine); /* Space-separated UCI, "" if none */
int chess_status(ChessEngine* engine);              /* ChessStatus, or an error < 0 */
int chess_in_check(ChessEngine* engine);            /* 1 or 0, or an error < 0 */

/* Blocks until done. time_ms <= 0 means no limit. The limit also cuts off the running
 * depth; if not even depth 1 finished, the callback is called once with depth 0 and a
 * legal move. To cancel earlier, terminate the hosting worker. */
int chess_search(ChessEngine* engine, int depth, int time_ms, ChessSearchCallback on_depth,
                 void* user_data);

#ifdef __cplusplus
}
#endif

#endif /* CHESS_ENGINE_API_H */

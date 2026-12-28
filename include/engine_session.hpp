#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "board.hpp"
#include "move.hpp"
#include "network.hpp"
#include "search.hpp"
#include "tt.hpp"

// =============================================================================
// EngineSession
// One self-contained game + engine: board, transposition table, network, search
// and game history. Performs no console or file I/O, so it can be driven by the
// UCI adapter natively or by a C ABI in WebAssembly.
// While a search is running (i.e. from inside its depth callback) every operation
// that would change the session is rejected; queries remain safe.
// Large object (search tables): prefer heap or static storage.
// =============================================================================

enum class GameStatus : int {
    ONGOING = 0,
    CHECKMATE = 1,  // Side to move is mated
    STALEMATE = 2,
    DRAW_REPETITION = 3,
    DRAW_FIFTY_MOVES = 4
};

class EngineSession {
public:
    static constexpr size_t kDefaultHashMb = 16;
    static constexpr size_t kMinHashMb = 1;
    static constexpr size_t kMaxHashMb = 1024;

    explicit EngineSession(size_t ttSizeMb = kDefaultHashMb);

    // search_ refers to sibling members, so a session must stay where it was built
    EngineSession(const EngineSession&) = delete;
    EngineSession& operator=(const EngineSession&) = delete;

    // Resets to the starting position and forgets everything learned by past searches
    bool newGame();

    // Starts a new history from 'fen'. Returns false (state unchanged) if it is invalid
    bool setPosition(const std::string& fen);

    // Plays a legal move in UCI notation. Returns false (state unchanged) otherwise
    bool applyMove(const std::string& uciMove);

    std::string fen() const { return board_.toFen(); }
    std::vector<std::string> legalMoves() const;
    GameStatus status() const;
    bool inCheck() const;

    // Loads network weights from memory. Returns false (state unchanged) if invalid
    bool loadWeights(const void* data, size_t size);

    // Replaces the network, e.g. with one a native front end loaded from a file
    bool setNetwork(const NN::Network& network);

    // Resizes (and empties) the transposition table, clamped to the range above.
    // Returns false (table unchanged) during a search or if memory runs out
    bool setHashSize(size_t mb);
    size_t hashEntries() const { return tt_.entryCount(); }
    // For a front end that lets further searches share it; they must not outlive a call
    // that resizes or clears it
    TranspositionTable& table() { return tt_; }

    // Static evaluation of the current position, from the side to move's point of view
    int evaluate() { return search_.staticEvaluation(board_); }

    // Searches the current position; timeLimitMs <= 0 means no time limit.
    // A nested call from 'onDepth' is rejected with an empty result (depth 0)
    SearchInfo search(int depth, long long timeLimitMs = 0, const DepthCallback& onDepth = {});

    // As above, with separate soft and hard time limits
    SearchInfo search(const SearchLimits& limits, const DepthCallback& onDepth = {});

    // Converts a Move to UCI notation (e.g. "e2e4", "e7e8q"; null move is "0000")
    static std::string moveToUci(Move m);

    // Matches UCI notation against the legal moves; null move if there is no match
    Move parseMove(const std::string& uciMove) const;

    // True while inside search(), i.e. when called from its depth callback
    bool isSearching() const { return searching_; }

    const Board& board() const { return board_; }
    const std::vector<Key>& gameHistory() const { return gameHistory_; }

    // Read-only: changing weights must go through the session, which clears the TT
    const NN::Network& network() const { return nn_; }

private:
    Board board_;
    TranspositionTable tt_;
    NN::Network nn_;
    Search search_{tt_, &nn_};
    std::vector<Key> gameHistory_{};     // Plain Zobrist keys, consumed by the search
    std::vector<Key> repetitionKeys_{};  // Same positions, ignoring unusable en passant squares
    bool searching_{false};

    void resetHistory();
    void recordPosition();
};

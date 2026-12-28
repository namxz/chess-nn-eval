#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "board.hpp"
#include "move.hpp"
#include "tt.hpp"

namespace NN { class Network; }

// -----------------------------------------------------------------------------
// Score constants
// -----------------------------------------------------------------------------

namespace Score {

constexpr int INF        = 1'000'000;
constexpr int MATE       =   100'000; // Base mate score
constexpr int MATE_BOUND =    90'000; // Anything above this is a forced mate

constexpr bool isMateScore(int s) { return s > MATE_BOUND || s < -MATE_BOUND; }
constexpr int  mateIn(int ply)    { return MATE - ply; }   // We deliver mate
constexpr int  matedIn(int ply)   { return -(MATE - ply); } // We get mated

} // namespace Score

// -----------------------------------------------------------------------------
// SearchInfo — output returned by the engine after a search
// -----------------------------------------------------------------------------

struct SearchInfo {
    Move bestMove{};  // Best move found
    int  score{0};    // Score from side-to-move's POV (centipawns or mate)
    int  depth{0};    // Depth reached
    long nodes{0};    // Total nodes visited

    // Principal variation from the root, legal in sequence and at most
    // min(depth, kMaxPvLength) moves. Starts with bestMove; empty only if bestMove is
    // null or, after a corrupt cache entry, not legal
    std::vector<Move> pv{};

    static constexpr size_t kMaxPvLength = 32;
};

// Invoked after each completed iterative deepening depth
using DepthCallback = std::function<void(const SearchInfo&)>;

// -----------------------------------------------------------------------------
// Search engine
// -----------------------------------------------------------------------------

class Search {
public:
    explicit Search(TranspositionTable& tt, const NN::Network* nn = nullptr)
        : tt_(tt), nn_(nn) {}

    // Iterative deepening entry point — searches to maxDepth
    // gameHistory holds Zobrist hashes from the game to detect repetition draws
    SearchInfo think(Board& board, int maxDepth, const std::vector<Key>& gameHistory = {},
                     long long timeLimitMs = 0, const DepthCallback& onDepth = {});

    // Forgets the move ordering statistics gathered by previous searches
    void clear();

private:
    TranspositionTable& tt_;
    const NN::Network* nn_{nullptr};
    long nodes_{0};
    
    // Position history (Zobrist keys) for repetition detection
    std::vector<Key> historyKeys_{};
    bool isRepetition(Key hash) const;
    
    // -------------------------------------------------------------------------
    // Move ordering tables
    // -------------------------------------------------------------------------

    // Killer moves: 2 quiet moves per ply that caused a beta cutoff
    static constexpr int kMaxPly = 64;
    Move killers_[kMaxPly][2]{};

    // History heuristic: [colour][from][to] — incremented on beta cutoffs
    int history_[2][64][64]{};

    // Scores a move for ordering (higher = search first)
    int scoreMove(const Board& board, const Move& m, const Move& ttMove, int ply) const;

    // Material + piece-square table or neural evaluation (side-to-move POV)
    int evaluate(const Board& board);

    // Longest line quiescence may add below the main search, check evasions included
    static constexpr int kMaxQuiescePly = 12;

    // Captures-only search to reach a quiet position (avoids horizon effect).
    // pliesLeft counts down from kMaxQuiescePly; at 0 the static evaluation stands
    int quiesce(Board& board, int alpha, int beta, int ply, int pliesLeft = kMaxQuiescePly);

    // Core negamax alpha-beta with TT
    int alphaBeta(Board& board, int depth, int alpha, int beta, int ply,
                  std::vector<Move>& pv);
};

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <optional>
#include <vector>

#include "board.hpp"
#include "history.hpp"
#include "move.hpp"
#include "movegen.hpp"
#include "network.hpp"
#include "tt.hpp"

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

// Signed distance to mate in full moves, or 0 if 's' is not a mate score
constexpr int mateInMoves(int s) {
    if (!isMateScore(s)) return 0;
    int moves = (MATE - (s > 0 ? s : -s) + 1) / 2;
    return s > 0 ? moves : -moves;
}

} // namespace Score

// -----------------------------------------------------------------------------
// SearchInfo — output returned by the engine after a search
// -----------------------------------------------------------------------------

struct SearchInfo {
    Move bestMove{};  // Best move found
    int  score{0};    // Score from side-to-move's POV (centipawns or mate)
    int  depth{0};    // Deepest completed; 0 if a limit stopped depth 1
    long long nodes{0};  // Total nodes visited (64-bit also where long is 32)
    // Set where an unfinished depth gave a move that only failed high: it scores at
    // least 'score'
    bool lowerBound{false};

    // Principal variation from the root, legal in sequence and at most
    // min(depth, kMaxPvLength) moves. Starts with bestMove; empty only if bestMove is
    // null or, after a corrupt cache entry, not legal
    std::vector<Move> pv{};

    static constexpr size_t kMaxPvLength = 32;
};

// Invoked after each completed iterative deepening depth
using DepthCallback = std::function<void(const SearchInfo&)>;

// -----------------------------------------------------------------------------
// SearchLimits — when a search stops; 0 means no time limit
// -----------------------------------------------------------------------------

struct SearchLimits {
    int depth{0};
    long long softMs{0};  // No new depth starts after this
    long long hardMs{0};  // The running depth is abandoned after this
    long long nodes{0};   // As hardMs, but counted in nodes, so it is reproducible
    long long softNodes{0};  // As softMs, likewise in nodes

    // Flags another thread may set; owned and reset by the caller, so that one set before
    // the search starts is not lost. 'stop' ends the search once depth 1 has given a move.
    // While 'ponder' is true the other limits wait; the clock starts when it turns false
    const std::atomic<bool>* stop{nullptr};
    const std::atomic<bool>* ponder{nullptr};

    // Above 0, this search helps another one on the same table: it skips some depths, so
    // that the two differ, leaves the ageing of the table to the other, and obeys 'stop'
    // from the first node on, as nobody needs its move
    int helper{0};
    // Where to leave the node count now and then, for another thread to read
    std::atomic<long long>* nodeCounter{nullptr};

    // A single time budget: cut off at it, and start no depth past half of it
    static SearchLimits timeLimited(int depth, long long timeLimitMs) {
        if (timeLimitMs <= 0) return {depth, 0, 0};
        return {depth, std::max(timeLimitMs / 2, 1LL), timeLimitMs};
    }
};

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

    // As above, with separate soft and hard time limits
    SearchInfo think(Board& board, const SearchLimits& limits,
                     const std::vector<Key>& gameHistory = {}, const DepthCallback& onDepth = {});

    // The soft limit for what the search has seen: more while the best move changes,
    // other moves take much of the work or the score falls, less when all is settled.
    // Never past the hard limit, and a limit that is both is left alone
    static long long scaledSoftLimit(long long softMs, long long hardMs, int stableDepths,
                                     double bestShare, int scoreDrop);

    // The evaluation the search would use for this position (side-to-move POV)
    int staticEvaluation(const Board& board) {
        accumulator_.computed = false;  // The weights may have changed since a search
        return evaluate(board);
    }

    // What the captures-only search makes of a position in the window (alpha, beta)
    int quiescence(Board& board, int alpha, int beta) {
        accumulator_.computed = false;
        return quiesce(board, alpha, beta, 0);
    }

    // Forgets the move ordering statistics gathered by previous searches
    void clear();

    // Read-only views of the move ordering statistics
    int historyScore(Colour c, Square from, Square to) const {
        return history_[static_cast<int>(c)][static_cast<int>(from)][static_cast<int>(to)];
    }
    Move killerMove(int ply, int slot) const { return killers_[ply][slot]; }
    const MoveHistories& histories() const { return histories_; }
    // What past searches currently add to the evaluation of 'board'
    int correctionOf(const Board& board) const;
    int longestNullRun() const { return longestNullRun_; }  // Null moves in a row, last search
    // Singular verification searches of the last search, and how many were ever nested
    long long singularSearches() const { return singularSearches_; }
    int deepestSingularNesting() const { return deepestSingularNesting_; }

    // Whether the cached move of a node is worth testing for being the only good one
    static bool isSingularCandidate(const TTEntry& entry, int depth, size_t moveCount);

    // Whether a node's score says that the evaluation was off. A capture or promotion explains
    // a difference by itself, and a bound only counts beyond what was expected
    static bool showsCorrection(int expected, int score, TTFlag flag, Move best);

    // Bounded as every history is (see history.hpp), so none outranks killers or captures
    static constexpr int kMaxHistory = ::kMaxHistory;
    static int updatedHistory(int entry, int bonus) { return gravityUpdate(entry, bonus); }

private:
    TranspositionTable& tt_;
    const NN::Network* nn_{nullptr};
    NN::Accumulator accumulator_{};  // Follows the positions being evaluated
    long long nodes_{0};

    // Search limits; 0 means none
    std::chrono::steady_clock::time_point startTime_{};
    long long hardMs_{0};
    long long nodeLimit_{0};
    // The best root move finished so far in the running depth, null if none. Its score,
    // whether that only failed high, and the nodes it took of its window's
    Move rootBest_{};
    int rootScore_{0};
    bool rootFailedHigh_{false};
    long long rootBestNodes_{0};
    long long rootWindowStart_{0};
    bool aborted_{false};
    const std::atomic<bool>* stop_{nullptr};
    const std::atomic<bool>* ponder_{nullptr};  // Null once the ponder move was played
    std::atomic<long long>* nodeCounter_{nullptr};
    int helper_{0};
    bool pondering();
    long long elapsedMs() const;
    bool outOfTime();

    int longestNullRun_{0};
    long long singularSearches_{0};
    int singularNesting_{0};
    int deepestSingularNesting_{0};

    int rootDepth_{0};  // Depth of the running iteration; limits the check extensions

    // Deepest node of the main search; bounds the recursion and the per-ply arrays
    static constexpr int kMaxPly = 128;

    // Principal variations: row 'ply' holds the line found from that ply on. Fixed
    // arrays, so that no node allocates
    Move pv_[kMaxPly][SearchInfo::kMaxPvLength]{};
    size_t pvLength_[kMaxPly]{};
    void updatePv(Move m, int ply);
    
    // Position history (Zobrist keys) for repetition detection
    std::vector<Key> historyKeys_{};
    size_t repetitionStart_{0};  // Keys before this precede a null move
    bool isRepetition(const Board& board) const;
    
    // -------------------------------------------------------------------------
    // Move ordering tables
    // -------------------------------------------------------------------------

    // Killer moves: 2 quiet moves per ply that caused a beta cutoff
    Move killers_[kMaxPly][2]{};

    // History heuristic: [colour][from][to] — raised by a beta cutoff, lowered for the
    // quiet moves that were tried before the one that cut
    int history_[2][64][64]{};

    // Continuation history of pairs of moves, and capture history
    MoveHistories histories_{};

    // Per ply of the line: the move leading on from it (no piece after a null move), its
    // static evaluation (kNoEval in check) and the move a singular search leaves out
    struct PlyState {
        Move move{};
        Piece piece{Piece::NONE};
        int staticEval{TTEntry::kNoEval};
        Move excluded{};
    };
    PlyState stack_[kMaxPly]{};

    // The continuation tables of the moves one and two plies above a node; null where
    // there is none
    using Continuations = std::array<PieceToHistory*, 2>;
    Continuations continuationsAt(int ply);

    // Everything known about a quiet move from earlier cut-offs
    int quietHistory(const Board& board, Move m, const Continuations& continuations) const;

    // Ordering score of a capture or promotion: victim first, then capture history
    int captureScore(const Board& board, Move m) const;

    // Credits the move that cut off and debits those searched in vain before it
    void rewardCutoff(const Board& board, Move best, const MoveList& quietsTried,
                      const MoveList& capturesTried, int depth, int ply);

    // Plies to take off a late move that is quiet or loses material; 'index' counts the
    // moves before it
    int lateMoveReduction(const Board& board, Move m, size_t index, int depth, int ply,
                          bool pvNode, bool improving, int history) const;

    // Cuts off a whole zero-window node without searching its moves: reverse futility,
    // razoring and null move pruning
    std::optional<int> pruneNode(Board& board, int depth, int alpha, int beta, int staticEval,
                                 bool improving, int ply, int nullRun);

    // Searches every move but 'excluded' at about half the depth, against 'beta'
    int searchWithout(Board& board, Move excluded, int depth, int beta, int ply);

    // Scores a move for ordering (higher = search first)
    int scoreMove(const Board& board, const Move& m, const Move& ttMove, int ply) const;

    // Neural or hand-made evaluation (side-to-move POV)
    int evaluate(const Board& board);

    // The same, taken from the cached entry where it has it
    int cachedEvaluation(const Board& board, const TTEntry& entry);

    CorrectionHistory corrections_{};  // How far searches have ended from the evaluation

    // 'eval' plus the correction for this position, kept clear of mate scores
    int correctedEval(const Board& board, int eval) const;

    void learnCorrection(const Board& board, int eval, int score, TTFlag flag, Move best,
                         int depth);

    // Longest line quiescence may add below the main search, check evasions included
    static constexpr int kMaxQuiescePly = 12;

    // Captures-only search to reach a quiet position (avoids horizon effect).
    // pliesLeft counts down from kMaxQuiescePly; at 0 the static evaluation stands
    int quiesce(Board& board, int alpha, int beta, int ply, int pliesLeft = kMaxQuiescePly);

    // Principal variation search: negamax alpha-beta with TT, where every move after the
    // first only has to be shown not to beat it
    // nullRun counts the null moves played in a row to reach this node
    int alphaBeta(Board& board, int depth, int alpha, int beta, int ply, int nullRun = 0);

    // Passes the turn: true if the opponent, moving twice, still cannot stay below beta
    bool nullMoveCutsOff(const Board& board, int depth, int beta, int reduction, int ply,
                         int nullRun);

    // Searches the position after one move, 'reduction' plies shallower at first
    int searchMove(Board& child, int depth, int alpha, int beta, int ply, int reduction,
                   bool isFirst);

    // One iteration at the root, in a window around the score of the previous one
    int aspirationSearch(Board& board, int depth, int previous);
};

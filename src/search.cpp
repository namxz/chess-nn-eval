#include "../include/search.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>

#include "../include/evaluate.hpp"
#include "../include/movegen.hpp"
#include "../include/see.hpp"
#include "../include/zobrist.hpp"
#include "../include/network.hpp"


namespace {

// For delta pruning only; the evaluation has its own values
constexpr std::array<int, 6> kMaterial = {
    100,   // Pawn
    320,   // Knight
    330,   // Bishop
    500,   // Rook
    900,   // Queen
    20000  // King
};

}  // anonymous namespace

// =============================================================================
// evaluate() — centipawns from side-to-move's POV
// =============================================================================

int Search::evaluate(const Board& board) {
    if (const auto score = Eval::bareKingScore(board)) return *score;
    // If a neural network is loaded, use it for positional evaluation
    if (nn_ && nn_->isLoaded()) {
        return nn_->evaluate(board, accumulator_);
    }
    return Eval::evaluate(board);
}

int Search::cachedEvaluation(const Board& board, const TTEntry& entry) {
    // A saturated one is not exact (only extreme weights get there), so it is redone
    const bool usable = entry.eval != TTEntry::kNoEval && std::abs(entry.eval) < TTEntry::kMaxEval;
    return usable ? entry.eval : evaluate(board);
}

int Search::correctionOf(const Board& board) const {
    // The score against a bare king is a plan for the win, not an estimate to improve on
    return Eval::bareKingScore(board) ? 0 : corrections_.correction(board);
}

int Search::correctedEval(const Board& board, int eval) const {
    constexpr int kLimit = Score::MATE_BOUND - 1;
    return std::clamp(eval + correctionOf(board), -kLimit, kLimit);
}

bool Search::showsCorrection(int expected, int score, TTFlag flag, Move best) {
    if (Score::isMateScore(score)) return false;
    // Failing low, no move is known to be best
    if (flag != TTFlag::UPPERBOUND && (best.isCapture() || best.isPromotion())) return false;
    if (flag == TTFlag::LOWERBOUND) return score > expected;
    if (flag == TTFlag::UPPERBOUND) return score < expected;
    return true;
}

void Search::learnCorrection(const Board& board, int eval, int score, TTFlag flag, Move best,
                             int depth) {
    // Shallow results say little, and without them a fresh search of a few plies stays
    // exact. Nor from a won endgame: other positions share its entries
    constexpr int kMinDepth = 3;
    if (depth < kMinDepth || Eval::bareKingScore(board)) return;
    if (showsCorrection(correctedEval(board, eval), score, flag, best)) {
        corrections_.update(board, score - eval, depth);
    }
}

// =============================================================================
// isRepetition() — returns true if position occurred in history or search line
// =============================================================================

// A position cannot recur across a capture, pawn move or null move, and only every
// second earlier position has the same side to move
bool Search::isRepetition(const Board& board) const {
    size_t reach = std::min(static_cast<size_t>(board.halfmoveClock()),
                            historyKeys_.size() - repetitionStart_);
    for (size_t back = 2; back <= reach; back += 2) {
        if (historyKeys_[historyKeys_.size() - back] == board.key()) return true;
    }
    return false;
}

// =============================================================================
// Time control
// =============================================================================

long long Search::elapsedMs() const {
    auto elapsed = std::chrono::steady_clock::now() - startTime_;
    return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
}

// Starts the clock when it first sees that the ponder move was played
bool Search::pondering() {
    if (ponder_ && !ponder_->load(std::memory_order_relaxed)) {
        ponder_ = nullptr;
        startTime_ = std::chrono::steady_clock::now();
    }
    return ponder_ != nullptr;
}

// Called once per node. The clock is read only every 2048 nodes, and never without a
// limit, so untimed searches stay deterministic
bool Search::outOfTime() {
    if (nodeCounter_ && (nodes_ & 1023) == 0) {
        nodeCounter_->store(nodes_, std::memory_order_relaxed);
    }
    // Depth 1 is left to finish: it takes no time and gives a searched move
    if (stop_ && (rootDepth_ > 1 || helper_ > 0) && stop_->load(std::memory_order_relaxed)) aborted_ = true;
    if (pondering()) return aborted_;
    if (nodeLimit_ > 0 && nodes_ >= nodeLimit_) aborted_ = true;
    if (!aborted_ && hardMs_ > 0 && (nodes_ & 2047) == 0) aborted_ = elapsedMs() >= hardMs_;
    return aborted_;
}

long long Search::scaledSoftLimit(long long softMs, long long hardMs, int stableDepths,
                                  double bestShare, int scoreDrop) {
    // By how many depths in a row the best move has stayed
    constexpr std::array<double, 5> kStability = {1.6, 1.35, 1.15, 1.0, 0.9};
    constexpr double kShareBase = 1.84;      // Less the share of nodes on the best move
    constexpr int kMaxScoreDrop = 100;       // Centipawns that count at most
    constexpr double kDropDivisor = 197.87;  // So up to half as long again

    if (softMs <= 0 || softMs >= hardMs) return softMs;
    const int settled = std::clamp(stableDepths, 0, static_cast<int>(kStability.size()) - 1);
    const double scale = kStability[static_cast<size_t>(settled)] *
                         (kShareBase - std::clamp(bestShare, 0.0, 1.0)) *
                         (1.0 + std::clamp(scoreDrop, 0, kMaxScoreDrop) / kDropDivisor);
    const double scaled = static_cast<double>(softMs) * scale;
    if (scaled >= static_cast<double>(hardMs)) return hardMs;
    return std::max(static_cast<long long>(scaled), 1LL);
}

// =============================================================================
// Draws and mate scores
// =============================================================================

namespace {

// Drawn whatever the search would find: nobody can mate, or 50 moves each have passed
// without a capture or pawn move (unless the last of them gave mate)
bool isDrawByRule(const Board& board) {
    if (board.isDeadPosition()) return true;
    if (board.halfmoveClock() < 100) return false;
    if (!isInCheck(board, board.sideToMove())) return true;

    MoveList moves;
    generateLegalMoves(board, moves);
    return !moves.empty();
}

// Mate scores count plies from the root, but a cached position can be reached at any
// ply, so the table holds them counted from the node itself
int scoreToTT(int score, int ply) {
    if (!Score::isMateScore(score)) return score;
    return score > 0 ? score + ply : score - ply;
}

int scoreFromTT(int score, int ply) {
    if (!Score::isMateScore(score)) return score;
    return score > 0 ? score - ply : score + ply;
}

// The cached score, if its bound settles a node with this window
std::optional<int> ttCutoff(const TTEntry& entry, int alpha, int beta, int ply) {
    const int score = scoreFromTT(entry.score, ply);
    if (entry.flag == TTFlag::EXACT || (entry.flag == TTFlag::LOWERBOUND && score >= beta) ||
        (entry.flag == TTFlag::UPPERBOUND && score <= alpha)) {
        return score;
    }
    return std::nullopt;
}

// A searched score judges better than a static one where its bound points past it.
// Mate scores are no judgement of material, and near the 50-move limit a cached score
// may come from a fresher clock. 'lower' lets an upper bound pull the evaluation down
int refinedEval(const TTEntry& entry, int eval, int halfmoveClock, bool lower) {
    if (entry.flag == TTFlag::NONE || Score::isMateScore(entry.score) || halfmoveClock >= 90) {
        return eval;
    }
    const bool better = entry.flag == TTFlag::EXACT ||
                        (entry.flag == TTFlag::LOWERBOUND ? entry.score > eval
                                                          : lower && entry.score < eval);
    return better ? entry.score : eval;
}

}  // namespace

// =============================================================================
// scoreMove() — assigns an ordering priority to a move (higher = search first)
// =============================================================================

namespace {

// MVV-LVA lookup: index by PieceType (0=Pawn … 5=King)
constexpr int kMvvLvaVictim[6]   = { 100, 200, 300, 400, 500, 600 };
constexpr int kMvvLvaAttacker[6] = {   1,   2,   3,   4,   5,   6 };

constexpr int kCaptureScore = 1'000'000;
constexpr int kLosingCaptureScore = -1'000'000;  // Below every quiet move
constexpr int kUnscoredQuiet = 0;

// Stable insertion sort of the moves from 'first' to before 'last', best first. Unlike
// std::sort, equal scores keep their order, so every compiler searches the same tree; each
// move is scored only once
template <typename Score>
void orderMoves(MoveList& moves, size_t first, size_t last, Score scoreOf) {
    std::array<int, MoveList::MAX_MOVES> scores;
    for (size_t i = first; i < last; ++i) {
        Move m = moves[i];
        int score = scoreOf(m);
        size_t j = i;
        for (; j > first && scores[j - 1] < score; --j) {
            moves[j] = moves[j - 1];
            scores[j] = scores[j - 1];
        }
        moves[j] = m;
        scores[j] = score;
    }
}

template <typename Score>
void orderMoves(MoveList& moves, Score scoreOf) {
    orderMoves(moves, 0, moves.size(), scoreOf);
}

// Piece captured by a move (en passant takes a pawn that is not on the target square)
PieceType capturedType(const Board& board, const Move& m) {
    if (m.flag() == MoveFlag::EN_PASSANT) return PieceType::PAWN;
    return typeOf(board.pieceAt(m.to()));
}

}  // namespace

namespace {

// Victim classes are 100 apart in the MVV-LVA table. Scaled up, history (and the
// attacker after it) orders captures within one class without crossing into another
constexpr int kVictimScale = 100;
constexpr int kCaptureHistoryDivisor = 4;  // +-4096, under half of a class

}  // namespace

int Search::captureScore(const Board& board, Move m) const {
    const PieceType victim = capturedType(board, m);
    int gain = 0;
    int attacker = 0;
    const Piece piece = board.pieceAt(m.from());
    if (victim != PieceType::NONE) gain += kMvvLvaVictim[static_cast<int>(victim)];
    if (m.isPromotion()) gain += kMvvLvaVictim[static_cast<int>(m.promotionPieceType())];
    if (gain > 0) attacker = kMvvLvaAttacker[static_cast<int>(typeOf(piece))];
    const int history = victim != PieceType::NONE
                            ? histories_.capture(piece, m.to(), victim) / kCaptureHistoryDivisor
                            : 0;
    return gain * kVictimScale + history - attacker * kVictimScale;
}

Search::Continuations Search::continuationsAt(int ply) {
    Continuations tables{};
    for (int back = 1; back <= 2; ++back) {
        if (ply < back || stack_[ply - back].piece == Piece::NONE) continue;
        const PlyState& earlier = stack_[ply - back];
        tables[back - 1] = &histories_.after(earlier.piece, earlier.move.to());
    }
    return tables;
}

int Search::quietHistory(const Board& board, Move m, const Continuations& continuations) const {
    const auto piece = static_cast<size_t>(board.pieceAt(m.from()));
    int score = historyScore(board.sideToMove(), m.from(), m.to());
    for (const PieceToHistory* table : continuations) {
        if (table) score += (*table)[piece][static_cast<size_t>(m.to())];
    }
    return score;
}

int Search::scoreMove(const Board& board, const Move& m, const Move& ttMove, int ply) const {
    // 1. TT move — always search first
    if (m == ttMove) return 10'000'000;

    // 2. Captures and promotions — by victim, then capture history and attacker,
    // unless the exchange loses material: those come last
    if (m.isCapture() || m.isPromotion()) {
        const int base = see(board, m, 0) ? kCaptureScore : kLosingCaptureScore;
        return base + captureScore(board, m);
    }

    // 3. Killer moves — quiet moves that caused cutoffs at this ply
    if (ply < kMaxPly) {
        if (m == killers_[ply][0]) return 900'000;
        if (m == killers_[ply][1]) return 800'000;
    }

    // 4. The other quiet moves — by history, but only once their turn comes
    return kUnscoredQuiet;
}

// =============================================================================
// quiesce() — captures-only search to avoid the horizon effect
// =============================================================================

namespace {

// Delta pruning: the most a capture is assumed to gain beyond the captured piece
constexpr int kDeltaMargin = 200;

}  // namespace

int Search::quiesce(Board& board, int alpha, int beta, int ply, int pliesLeft) {
    ++nodes_;
    if (outOfTime()) return 0;  // Discarded by the caller
    if (ply > 0 && isDrawByRule(board)) return 0;

    // Any cached search is at least as deep as this one. Same limits as in alphaBeta
    TTEntry ttEntry;
    if (tt_.probe(board.key(), ttEntry) && beta - alpha == 1 && board.halfmoveClock() < 90) {
        if (const auto score = ttCutoff(ttEntry, alpha, beta, ply)) {
            return std::clamp(*score, alpha, beta);
        }
    }
    const int originalAlpha = alpha;
    Move bestMove = ttEntry.bestMove;
    int eval = TTEntry::kNoEval;  // Stays so in check, where none is needed
    auto save = [&](int score, TTFlag flag) {
        tt_.store(board.key(), bestMove, scoreToTT(score, ply), 0, flag, eval);
        return score;
    };

    MoveList moves;
    bool inCheck = isInCheck(board, board.sideToMove());

    if (inCheck) {
        // Standing pat is not an option in check: search every evasion.
        // Mate is tested before the cap, so it is always exact and never assumed.
        // The evaluation at the cap is approximate, as the check is still unresolved
        generateLegalMoves(board, moves);
        if (moves.empty()) return Score::matedIn(ply);
        if (pliesLeft <= 0) return std::clamp(evaluate(board), alpha, beta);
    }

    // Quiet moves are not generated below, so stalemate has to be looked for. Only a bare
    // king (with pawns) is likely enough to be stuck to be worth generating every move
    Colour us = board.sideToMove();
    if (!inCheck && !(board.pieces(us) & ~(board.pieces(us, PieceType::KING) |
                                           board.pieces(us, PieceType::PAWN)))) {
        generateLegalMoves(board, moves);
        if (moves.empty()) return 0;
        moves.clear();
    }

    int standPat = 0;
    if (!inCheck) {
        eval = cachedEvaluation(board, ttEntry);
        standPat = refinedEval(ttEntry, correctedEval(board, eval), board.halfmoveClock(), true);
        if (standPat >= beta) return save(beta, TTFlag::LOWERBOUND);
        if (standPat > alpha) alpha = standPat;
        if (pliesLeft <= 0) return alpha;
        generateCaptures(board, moves);
    }

    // However far behind a bare king is, taking the last piece that can mate draws
    const bool bareKing = board.pieces(us) == board.pieces(us, PieceType::KING);
    // The margin is in units of material, which a network's output need not follow
    bool deltaPruning = !inCheck && !bareKing && !(nn_ && nn_->isLoaded());

    orderMoves(moves, [&](const Move& m) {
        if (m == ttEntry.bestMove) return 2 * kCaptureScore;
        if (m.isCapture() || m.isPromotion()) return captureScore(board, m);
        return 0;  // A quiet evasion
    });
    for (const Move& m : moves) {
        if (!inCheck && !see(board, m, 0)) continue;  // Losing captures are not tried

        Board copy = board;
        copy.makeMove(m);
        tt_.prefetch(copy.key());

        // Skip captures that cannot lift the score to alpha, unless they give check or leave
        // a bare king, which is worth more than the piece
        const Colour them = copy.sideToMove();
        if (deltaPruning && !m.isPromotion() &&
            copy.pieces(them) != copy.pieces(them, PieceType::KING)) {
            int victimValue = kMaterial[static_cast<size_t>(capturedType(board, m))];
            if (standPat + victimValue + kDeltaMargin <= alpha &&
                !isInCheck(copy, copy.sideToMove())) {
                continue;
            }
        }

        int score = -quiesce(copy, -beta, -alpha, ply + 1, pliesLeft - 1);
        if (aborted_) return 0;
        if (score > alpha) {
            alpha = score;
            bestMove = m;
        }
        if (score >= beta) return save(beta, TTFlag::LOWERBOUND);
    }
    return save(alpha, alpha > originalAlpha ? TTFlag::EXACT : TTFlag::UPPERBOUND);
}

// =============================================================================
// Principal variation
// =============================================================================

void Search::updatePv(Move m, int ply) {
    const size_t tail = std::min(pvLength_[ply + 1], SearchInfo::kMaxPvLength - 1);
    pv_[ply][0] = m;
    std::copy_n(pv_[ply + 1], tail, pv_[ply] + 1);
    pvLength_[ply] = tail + 1;
}

// =============================================================================
// searchMove() — zero window first, full window only for a new best move
// =============================================================================

int Search::searchMove(Board& child, int depth, int alpha, int beta, int ply, int reduction,
                       bool isFirst) {
    if (isFirst) return -alphaBeta(child, depth - 1, -beta, -alpha, ply + 1);

    // Is the move better than the best so far? Ask cheaply, then at full depth
    int score = -alphaBeta(child, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
    // An aborted search returns no score, so nothing may be re-searched on its account
    if (!aborted_ && score > alpha && reduction > 0) {
        score = -alphaBeta(child, depth - 1, -alpha - 1, -alpha, ply + 1);
    }
    // It is better but not a cut-off: its exact score is wanted
    if (!aborted_ && score > alpha && score < beta) {
        score = -alphaBeta(child, depth - 1, -beta, -alpha, ply + 1);
    }
    return score;
}

// =============================================================================
// Late move reductions and history
// =============================================================================

namespace {

constexpr int kLmrMinDepth = 3;
constexpr size_t kLmrMinMove = 3;  // The first moves are searched in full
constexpr double kLmrBase = 0.81;
constexpr double kLmrDivisor = 2.11;
constexpr int kLosingCaptureReduction = 1;
constexpr int kLmrHistoryDivisor = Search::kMaxHistory;  // Three tables: up to 3 plies

// Reduction by depth and move number: the deeper and later, the less it is worth
const auto kReductions = [] {
    std::array<std::array<int, 64>, 64> table{};
    for (size_t depth = 1; depth < 64; ++depth) {
        for (size_t move = 1; move < 64; ++move) {
            table[depth][move] = static_cast<int>(
                kLmrBase + std::log(static_cast<double>(depth)) *
                               std::log(static_cast<double>(move)) / kLmrDivisor);
        }
    }
    return table;
}();

}  // namespace

int Search::lateMoveReduction(const Board& board, Move m, size_t index, int depth, int ply,
                              bool pvNode, bool improving, int history) const {
    if (depth < kLmrMinDepth || index < kLmrMinMove) return 0;
    if (m.isCapture() || m.isPromotion()) {
        return see(board, m, 0) ? 0 : std::min(kLosingCaptureReduction, depth - 2);
    }

    int reduction = kReductions[static_cast<size_t>(std::min(depth, 63))]
                               [std::min(index + 1, size_t{63})];
    if (pvNode) --reduction;
    if (!improving && !pvNode) ++reduction;  // Things are not going this side's way: look less
    if (m == killers_[ply][0] || m == killers_[ply][1]) --reduction;
    reduction -= history / kLmrHistoryDivisor;

    // The reduced search keeps at least one ply: never straight into quiescence
    return std::clamp(reduction, 0, depth - 2);
}

namespace {

// Grows with the depth of the cut-off, fast enough for a few of them to count
int historyBonus(int depth) {
    constexpr int kBonusSquare = 18;
    constexpr int kBonusLinear = 43;
    constexpr int kBonusMax = 2080;
    return std::min(kBonusSquare * depth * depth + kBonusLinear * depth, kBonusMax);
}

}  // namespace

void Search::rewardCutoff(const Board& board, Move best, const MoveList& quietsTried,
                          const MoveList& capturesTried, int depth, int ply) {
    const int bonus = historyBonus(depth);
    const Colour us = board.sideToMove();
    const Continuations continuations = continuationsAt(ply);

    auto updateQuiet = [&](Move m, int change) {
        int& entry = history_[static_cast<int>(us)][static_cast<int>(m.from())]
                             [static_cast<int>(m.to())];
        entry = updatedHistory(entry, change);
        const auto piece = static_cast<size_t>(board.pieceAt(m.from()));
        for (PieceToHistory* table : continuations) {
            if (table) addBonus((*table)[piece][static_cast<size_t>(m.to())], change);
        }
    };
    auto updateCapture = [&](Move m, int change) {
        const PieceType victim = capturedType(board, m);
        if (victim != PieceType::NONE) {
            addBonus(histories_.capture(board.pieceAt(m.from()), m.to(), victim), change);
        }
    };

    if (best.isCapture() || best.isPromotion()) {
        updateCapture(best, bonus);
    } else {
        // Shift killers: new killer -> slot 0, old 0 -> slot 1
        killers_[ply][1] = killers_[ply][0];
        killers_[ply][0] = best;
        updateQuiet(best, bonus);
        for (const Move& m : quietsTried) updateQuiet(m, -bonus);
    }
    // Whatever cut off, the captures tried before it did not
    for (const Move& m : capturesTried) updateCapture(m, -bonus);
}

// =============================================================================
// Pruning at shallow depth: only in zero-window nodes, out of check, away from mates
// =============================================================================

namespace {

constexpr int kIirDepth = 4;

// Reverse futility: this far above beta, the opponent will not catch up
constexpr int kRfpMaxDepth = 6;
constexpr int kRfpMargin = 76;  // Per ply left

// Razoring: this far below alpha, only captures could help, so ask quiescence
constexpr int kRazorMaxDepth = 3;
constexpr int kRazorBase = 184;
constexpr int kRazorMargin = 144;  // Per ply left

// Singular extension: the cached move is tested against the rest of the moves
constexpr int kSingularMinDepth = 7;
constexpr int kSingularDepthSlack = 3;  // How much shallower the cached bound may be
constexpr int kSingularMargin = 2;      // Per ply: how far below it the others must stay

constexpr int kNullMinDepth = 3;
constexpr int kNullBaseReduction = 3;
constexpr int kNullDepthDivisor = 4;    // One ply more per this much depth
constexpr int kNullEvalDivisor = 206;   // One ply more per this much above beta,
constexpr int kNullMaxEvalReduction = 3;  // up to this

// Futility: this far below alpha, a quiet move will not make up the difference
constexpr int kFutilityMaxDepth = 4;
constexpr int kFutilityBase = 95;
constexpr int kFutilityMargin = 95;  // Per ply left

// Late move pruning: with good ordering, the best move is among the first
constexpr int kLmpMaxDepth = 6;
constexpr int kLmpBase = 3;  // Plus depth squared

bool isHopelessQuiet(int depth, size_t index, int staticEval, int alpha, bool improving) {
    // Fewer moves where the evaluation has been getting worse
    const int count = (kLmpBase + depth * depth) * (improving ? 3 : 2) / 3;
    const bool late = depth <= kLmpMaxDepth && index >= static_cast<size_t>(count);
    const bool futile = depth <= kFutilityMaxDepth &&
                        staticEval + kFutilityBase + kFutilityMargin * depth <= alpha;
    return late || futile;
}

// Exchanges losing more than this per ply left are not worth searching
constexpr int kSeeMaxDepth = 6;
constexpr int kSeeCaptureMargin = 93;
constexpr int kSeeQuietMargin = 57;

bool isPrunableMove(const Board& board, Move m, int depth, size_t index, int staticEval,
                    int alpha, bool improving) {
    const bool isQuiet = !m.isCapture() && !m.isPromotion();
    if (isQuiet && isHopelessQuiet(depth, index, staticEval, alpha, improving)) return true;

    const int margin = isQuiet ? kSeeQuietMargin : kSeeCaptureMargin;
    return depth <= kSeeMaxDepth && !see(board, m, -margin * depth);
}

// A quiet move that has mostly failed here before is not worth a shallow search
constexpr int kHistoryPruneMaxDepth = 3;
constexpr int kHistoryPruneMargin = 2034;  // Per ply left

bool isBadHistory(int depth, int history) {
    return depth <= kHistoryPruneMaxDepth && history < -kHistoryPruneMargin * depth;
}

// Without pieces, having to move is often what loses (zugzwang)
bool hasPieces(const Board& board, Colour c) {
    return board.pieces(c) & ~(board.pieces(c, PieceType::PAWN) | board.pieces(c, PieceType::KING));
}

}  // namespace

bool Search::nullMoveCutsOff(const Board& board, int depth, int beta, int reduction, int ply,
                             int nullRun) {
    Board nullBoard = board;
    nullBoard.flipSideToMove();

    stack_[ply].piece = Piece::NONE;  // A pass is no move to follow up on
    longestNullRun_ = std::max(longestNullRun_, nullRun + 1);
    const size_t repetitionStart = repetitionStart_;
    repetitionStart_ = historyKeys_.size();
    const int score = -alphaBeta(nullBoard, depth - 1 - reduction, -beta, -beta + 1, ply + 1,
                                 nullRun + 1);
    repetitionStart_ = repetitionStart;
    return !aborted_ && score >= beta;
}

std::optional<int> Search::pruneNode(Board& board, int depth, int alpha, int beta,
                                     int staticEval, bool improving, int ply, int nullRun) {
    // Reverse futility pruning, with a smaller margin where the evaluation is rising
    const int margin = kRfpMargin * (depth - (improving ? 1 : 0));
    if (depth <= kRfpMaxDepth && staticEval - margin >= beta) return staticEval - margin;

    // Razoring
    if (depth <= kRazorMaxDepth && staticEval + kRazorBase + kRazorMargin * depth <= alpha) {
        const int score = quiesce(board, alpha, beta, ply);
        if (aborted_ || score <= alpha) return score;
    }

    // Null move pruning. Never right after another null move: two passes only repeat the
    // position at a lower depth
    if (nullRun == 0 && depth >= kNullMinDepth && staticEval >= beta &&
        hasPieces(board, board.sideToMove())) {
        const int reduction =
            kNullBaseReduction + depth / kNullDepthDivisor +
            std::min((staticEval - beta) / kNullEvalDivisor, kNullMaxEvalReduction);
        if (nullMoveCutsOff(board, depth, beta, reduction, ply, nullRun)) return beta;
    }
    return std::nullopt;
}

// =============================================================================
// Singular extensions
// =============================================================================

bool Search::isSingularCandidate(const TTEntry& entry, int depth, size_t moveCount) {
    const bool lowerBound = entry.flag == TTFlag::EXACT || entry.flag == TTFlag::LOWERBOUND;
    return depth >= kSingularMinDepth && moveCount > 1 && !entry.bestMove.isNull() &&
           lowerBound && entry.depth >= depth - kSingularDepthSlack &&
           !Score::isMateScore(entry.score);
}

int Search::searchWithout(Board& board, Move excluded, int depth, int beta, int ply) {
    ++singularSearches_;
    deepestSingularNesting_ = std::max(deepestSingularNesting_, ++singularNesting_);
    stack_[ply].excluded = excluded;
    const int score = alphaBeta(board, (depth - 1) / 2, beta - 1, beta, ply);
    stack_[ply].excluded = Move{};
    --singularNesting_;
    pvLength_[ply] = 0;  // Its line is not this node's
    return score;
}

// =============================================================================
// alphaBeta() — core minimax search with alpha-beta pruning and TT
// =============================================================================

int Search::alphaBeta(Board& board, int depth, int alpha, int beta, int ply, int nullRun) {
    ++nodes_;
    pvLength_[ply] = 0;
    if (outOfTime()) return 0;  // Discarded by the caller

    // Draws come before the horizon, and before the TT, whose key has neither clock nor
    // history. A position seen earlier in the game or higher in the tree scores as one
    if (ply > 0 && (isDrawByRule(board) || isRepetition(board))) return 0;
    // Check extension: a forced reply costs little and must not end at the horizon. No
    // line is extended beyond twice the depth asked for
    const bool inCheck = isInCheck(board, board.sideToMove());
    if (inCheck && ply > 0 && ply < 2 * rootDepth_) ++depth;

    if (depth <= 0) return quiesce(board, alpha, beta, ply);
    if (ply >= kMaxPly - 1) return evaluate(board);
    Key hash = board.key();
    const bool pvNode = beta - alpha > 1;
    // Set in a singular search, whose result is not the position's: the cache neither
    // cuts it off nor learns from it
    const Move excluded = stack_[ply].excluded;

    // TT probe; the cached move always serves for ordering. No score cut-off in PV nodes,
    // the root among them, as the score knows nothing of the game history, nor near the
    // 50-move limit, which may fall inside a line that was cached with a fresher clock
    TTEntry ttEntry;
    if (tt_.probe(hash, ttEntry) && !pvNode && excluded.isNull() && board.halfmoveClock() < 90 &&
        ttEntry.depth >= depth) {
        if (const auto score = ttCutoff(ttEntry, alpha, beta, ply)) return *score;
    }

    // Internal iterative reduction: without a cached move the ordering is poor, so look
    // less deeply now; a later visit has one
    if (ply > 0 && depth >= kIirDepth && ttEntry.bestMove.isNull()) --depth;

    const bool prunable = !pvNode && !inCheck && !Score::isMateScore(alpha) &&
                          !Score::isMateScore(beta);
    const int eval = inCheck ? TTEntry::kNoEval : cachedEvaluation(board, ttEntry);
    // What pruning goes by; unused in check. Upper bounds are left out here: they come
    // largely from pruned nodes and made the tree grow
    const int staticEval =
        inCheck ? 0
                : refinedEval(ttEntry, correctedEval(board, eval), board.halfmoveClock(), false);

    // Is the evaluation higher than at this side's previous turn?
    stack_[ply].staticEval = inCheck ? TTEntry::kNoEval : staticEval;
    const bool improving = !inCheck && ply >= 2 &&
                           stack_[ply - 2].staticEval != TTEntry::kNoEval &&
                           staticEval > stack_[ply - 2].staticEval;

    if (prunable && excluded.isNull()) {
        const auto score =
            pruneNode(board, depth, alpha, beta, staticEval, improving, ply, nullRun);
        if (aborted_) return 0;
        if (score) return *score;
    }

    MoveList moves;
    generateLegalMoves(board, moves);

    if (moves.empty()) return inCheck ? Score::matedIn(ply) : 0;  // Mate or stalemate

    // Move ordering: the cached move first. Many nodes are cut off before their quiet
    // moves, so those are only put in their place here
    Move ttMove = ttEntry.bestMove;
    size_t firstQuiet = 0;
    size_t lastQuiet = 0;
    orderMoves(moves, [&](const Move& m) {
        const int score = scoreMove(board, m, ttMove, ply);
        firstQuiet += score > kUnscoredQuiet;
        lastQuiet += score >= kUnscoredQuiet;
        return score;
    });
    const Continuations continuations = continuationsAt(ply);

    int bestScore = -Score::INF;
    Move bestMove = moves[0];
    TTFlag flag = TTFlag::UPPERBOUND;

    MoveList quietsTried;
    MoveList capturesTried;

    // Singular extension: if every other move falls well short of the cached one, look a
    // ply deeper at it. If they beat beta as well, several moves do, and the node is done.
    // Not inside another such search, nor beyond the reach of the other extensions
    int ttExtension = 0;
    if (ply > 0 && ply < 2 * rootDepth_ && singularNesting_ == 0 && moves[0] == ttMove &&
        isSingularCandidate(ttEntry, depth, moves.size())) {
        const int singularBeta = ttEntry.score - kSingularMargin * depth;
        const int score = searchWithout(board, ttMove, depth, singularBeta, ply);
        if (aborted_) return 0;
        if (score < singularBeta) {
            ttExtension = 1;
        } else if (singularBeta >= beta && !Score::isMateScore(singularBeta)) {
            return singularBeta;
        }
    }

    std::optional<CheckDetector> checks;  // Made once a move is about to be pruned

    for (size_t i = 0; i < moves.size(); ++i) {
        if (i == firstQuiet && i < lastQuiet) {
            orderMoves(moves, firstQuiet, lastQuiet,
                       [&](const Move& m) { return quietHistory(board, m, continuations); });
        }
        if (moves[i] == excluded) continue;

        // Only once a move that avoids mate has been searched, so that no node returns
        // -INF or a mate that the skipped moves would have escaped. Checks are kept
        const bool isQuiet = !moves[i].isCapture() && !moves[i].isPromotion();
        const bool mayPrune = prunable && bestScore > -Score::MATE_BOUND;
        const auto givesCheck = [&] {
            if (!checks) checks.emplace(board);
            return checks->givesCheck(moves[i]);
        };
        const bool hopeless =
            mayPrune && isPrunableMove(board, moves[i], depth, i, staticEval, alpha, improving);
        if (hopeless && !givesCheck()) continue;

        // The first move is neither pruned nor reduced
        const int history = isQuiet && i > 0 ? quietHistory(board, moves[i], continuations) : 0;
        const bool isKiller = moves[i] == killers_[ply][0] || moves[i] == killers_[ply][1];
        if (mayPrune && !hopeless && isQuiet && !isKiller && isBadHistory(depth, history) &&
            !givesCheck()) {
            continue;
        }
        Board copy = board;
        copy.makeMove(moves[i]);
        tt_.prefetch(copy.key());

        historyKeys_.push_back(hash);
        stack_[ply].move = moves[i];
        stack_[ply].piece = board.pieceAt(moves[i].from());

        // Evasions are never reduced
        const int reduction =
            inCheck ? 0
                    : lateMoveReduction(board, moves[i], i, depth, ply, pvNode, improving,
                                        history);

        const int extended = depth + (i == 0 ? ttExtension : 0);
        const long long nodesBefore = nodes_;
        // With the cached move left out, the second is the first searched
        const bool isFirst = bestScore == -Score::INF;
        int score = searchMove(copy, extended, alpha, beta, ply, reduction, isFirst);
        historyKeys_.pop_back();
        if (aborted_) return 0;  // An unfinished score must not reach the TT or history
        if (score > bestScore) {
            bestScore = score;
            bestMove = moves[i];
        }

        if (score > alpha) {
            alpha = score;
            flag = TTFlag::EXACT;
            if (ply == 0) {
                rootBest_ = moves[i];
                rootScore_ = score;
                rootFailedHigh_ = score >= beta;
                rootBestNodes_ = nodes_ - nodesBefore;
            }

            updatePv(moves[i], ply);
        }

        if (alpha >= beta) {
            flag = TTFlag::LOWERBOUND;
            rewardCutoff(board, moves[i], quietsTried, capturesTried, depth, ply);
            break;
        }
        (isQuiet ? quietsTried : capturesTried).push_back(moves[i]);
    }

    // Failing low, no move proved best: keep the one that was, for the re-search
    if (flag == TTFlag::UPPERBOUND && !ttMove.isNull()) bestMove = ttMove;

    // Out of check, and only for the position itself, not one with a move left out
    if (!inCheck && excluded.isNull()) {
        learnCorrection(board, eval, bestScore, flag, bestMove, depth);
    }

    // TT store: key, bestMove, score, depth, flag
    if (excluded.isNull()) tt_.store(hash, bestMove, scoreToTT(bestScore, ply), depth, flag, eval);

    return bestScore;
}

// =============================================================================
// clear() — resets killer moves and history heuristic for a new game
// =============================================================================

void Search::clear() {
    for (auto& plyKillers : killers_) {
        for (Move& m : plyKillers) m = Move{};
    }
    for (auto& byFrom : history_) {
        for (auto& byTo : byFrom) {
            for (int& score : byTo) score = 0;
        }
    }
    histories_.clear();
    corrections_.clear();
}

// =============================================================================
// rootPv() — the line reported for one completed depth
// =============================================================================

namespace {

// The searched line, or just bestMove when there is none.
// Replays it from the root and keeps the longest legal prefix of at most maxLength
// moves, so a reported line can always be played out
std::vector<Move> rootPv(const Board& root, const std::vector<Move>& line, Move bestMove,
                         size_t maxLength) {
    std::vector<Move> candidate = line;
    if (candidate.empty() || candidate.front() != bestMove) candidate = {bestMove};

    std::vector<Move> legal;
    Board board = root;
    for (const Move& m : candidate) {
        if (legal.size() >= maxLength || m.isNull()) break;

        MoveList moves;
        generateLegalMoves(board, moves);
        bool found = false;
        for (size_t i = 0; i < moves.size() && !found; ++i) found = (moves[i] == m);
        if (!found) break;

        board.makeMove(m);
        legal.push_back(m);
    }
    return legal;
}

}  // namespace

// =============================================================================
// aspirationSearch() — the score rarely moves far between depths
// =============================================================================

namespace {

constexpr int kTimeScaleDepth = 5;     // From here the soft limit follows the search

constexpr int kAspirationDepth = 4;    // Earlier scores jump too much to predict
constexpr int kAspirationWindow = 23;  // Either side of the previous score, then doubled
constexpr int kAspirationLimit = 400;  // Wider than this, a bound is given up

// Helpers must not all do the same work: each leaves out depths in its own rhythm, runs
// of 1, 2, 3, ... depths, with 2, 4, 6, ... helpers of different phase for each run length
bool skipsDepth(int helper, int depth) {
    int phase = helper - 1;
    int run = 1;
    for (; phase >= 2 * run; ++run) phase -= 2 * run;
    return (depth + phase) / run % 2 != 0;
}

}  // namespace

int Search::aspirationSearch(Board& board, int depth, int previous) {
    int alpha = -Score::INF;
    int beta = Score::INF;
    int window = kAspirationWindow;
    if (depth >= kAspirationDepth && !Score::isMateScore(previous)) {
        alpha = previous - window;
        beta = previous + window;
    }

    rootBest_ = Move{};
    while (true) {
        rootWindowStart_ = nodes_;
        int score = alphaBeta(board, depth, alpha, beta, 0);
        if (aborted_ || (score > alpha && score < beta)) return score;

        window *= 2;
        const bool giveUp = window > kAspirationLimit || Score::isMateScore(score);
        if (score <= alpha) {
            alpha = giveUp ? -Score::INF : score - window;
            rootBest_ = Move{};  // A move that failed high before has now been refuted
        } else {
            beta = giveUp ? Score::INF : score + window;
        }
    }
}

// =============================================================================
// think() — Iterative deepening search up to maxDepth
// =============================================================================

SearchInfo Search::think(Board& board, int maxDepth, const std::vector<Key>& gameHistory,
                         long long timeLimitMs, const DepthCallback& onDepth) {
    return think(board, SearchLimits::timeLimited(maxDepth, timeLimitMs), gameHistory, onDepth);
}

SearchInfo Search::think(Board& board, const SearchLimits& limits,
                         const std::vector<Key>& gameHistory, const DepthCallback& onDepth) {
    nodes_ = 0;
    aborted_ = false;
    hardMs_ = limits.hardMs;
    nodeLimit_ = limits.nodes;
    stop_ = limits.stop;
    ponder_ = limits.ponder;
    nodeCounter_ = limits.nodeCounter;
    helper_ = limits.helper;
    longestNullRun_ = 0;
    singularSearches_ = 0;
    singularNesting_ = 0;
    deepestSingularNesting_ = 0;
    std::fill(std::begin(stack_), std::end(stack_), PlyState{});
    historyKeys_.reserve(gameHistory.size() + kMaxPly);  // The line grows without reallocating
    historyKeys_.assign(gameHistory.begin(), gameHistory.end());
    repetitionStart_ = 0;
    // The line pushes the root itself; twice in the list would shift the side to move
    if (!historyKeys_.empty() && historyKeys_.back() == board.key()) historyKeys_.pop_back();
    accumulator_.computed = false;  // The weights may have changed since the last search
    if (limits.helper == 0) tt_.newSearch();

    // Old statistics fade, and killers belong to the plies of the previous root
    for (auto& byFrom : history_) {
        for (auto& byTo : byFrom) {
            for (int& score : byTo) score >>= 1;  // Floor: a sum of either sign halves
        }
    }
    histories_.age();
    for (auto& plyKillers : killers_) {
        for (Move& m : plyKillers) m = Move{};
    }

    SearchInfo info;
    info.depth = 0;
    info.nodes = 0;

    if (limits.softMs > 0 || limits.hardMs > 0) startTime_ = std::chrono::steady_clock::now();

    std::vector<Move> pv;  // The root line of the last depth, finished or not
    int stableDepths = 0;  // Depths in a row with the same best move

    // Iterative deepening: search depth 1, then depth 2, up to maxDepth
    for (int depth = 1; depth <= limits.depth; ++depth) {
        if (limits.helper > 0 && depth > 1 && skipsDepth(limits.helper, depth)) continue;
        rootDepth_ = depth;
        const Move previousBest = info.bestMove;
        const int previousScore = info.score;
        int score = aspirationSearch(board, depth, info.score);
        pv.assign(pv_[0], pv_[0] + pvLength_[0]);
        if (aborted_) break;  // See below for what an unfinished depth leaves
        const double bestShare = static_cast<double>(rootBestNodes_) /
                                 static_cast<double>(std::max(nodes_ - rootWindowStart_, 1LL));

        info.depth = depth;
        info.score = score;
        info.nodes = nodes_;

        info.bestMove = pv.empty() ? Move{} : pv[0];  // Empty only without legal moves
        info.pv = rootPv(board, pv, info.bestMove,
                         std::min(static_cast<size_t>(depth), SearchInfo::kMaxPvLength));

        if (onDepth) onDepth(info);

        stableDepths = info.bestMove == previousBest ? stableDepths + 1 : 0;

        // The next depth takes several times longer, so do not start it this late. The
        // first depths say too little to move that point
        const long long softMs =
            depth < kTimeScaleDepth
                ? limits.softMs
                : scaledSoftLimit(limits.softMs, limits.hardMs, stableDepths, bestShare,
                                  previousScore - score);
        if (!pondering() && softMs > 0 && elapsedMs() >= softMs) break;
        if (limits.softNodes > 0 && nodes_ >= limits.softNodes) break;

        // A mate ends the search, but pruning may have hidden a shorter one: only once the
        // depth is well past its length
        if (Score::isMateScore(score) && score > 0 && depth >= Score::MATE - score + 4) break;
    }

    info.nodes = nodes_;  // Includes an abandoned depth

    // The abandoned depth tried the previous best move first, so another that was
    // finished and came out ahead is the better choice. The depth stays the finished one
    if (aborted_ && info.depth > 0 && !rootBest_.isNull() && rootBest_ != info.bestMove) {
        info.bestMove = rootBest_;
        info.score = rootScore_;
        info.lowerBound = rootFailedHigh_;
        info.pv = rootPv(board, pv, rootBest_,
                         std::min(static_cast<size_t>(info.depth), SearchInfo::kMaxPvLength));
        if (onDepth) onDepth(info);
    }

    // Not even depth 1 finished, but a move still has to be played: the best root move
    // searched in full, or else any legal one
    if (info.depth == 0) {
        MoveList moves;
        generateLegalMoves(board, moves);
        if (!moves.empty()) {
            info.bestMove = pv.empty() ? moves[0] : pv[0];
            info.score = pv.empty() ? evaluate(board) : rootScore_;
            info.pv = {info.bestMove};
            if (onDepth) onDepth(info);
        } else if (isInCheck(board, board.sideToMove())) {
            info.score = Score::matedIn(0);
        }
    }
    return info;
}

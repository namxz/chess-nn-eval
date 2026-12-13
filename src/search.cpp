#include "../include/search.hpp"

#include <array>
#include <algorithm>
#include <chrono>

#include "../include/movegen.hpp"
#include "../include/zobrist.hpp"
#include "../include/network.hpp"


// =============================================================================
// Piece-Square Tables — White's perspective, a1 = index 0, h8 = index 63
// Black mirrors with index ^ 56 (flips the rank)
// Values in centipawns
// =============================================================================

namespace {

constexpr std::array<int, 6> kMaterial = {
    100,   // Pawn
    320,   // Knight
    330,   // Bishop
    500,   // Rook
    900,   // Queen
    20000  // King
};

// clang-format off
constexpr std::array<int, 64> kPawnPST = {
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0
};
constexpr std::array<int, 64> kKnightPST = {
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
};
constexpr std::array<int, 64> kBishopPST = {
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20
};
constexpr std::array<int, 64> kRookPST = {
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0
};
constexpr std::array<int, 64> kQueenPST = {
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20
};
constexpr std::array<int, 64> kKingPST = {
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20
};
// clang-format on

const std::array<const std::array<int, 64>*, 6> kPSTs = {&kPawnPST, &kKnightPST, &kBishopPST,
                                                         &kRookPST, &kQueenPST,  &kKingPST};

int scoreSide(const Board& board, Colour c) {
    int score = 0;
    bool isBlack = (c == Colour::BLACK);
    for (int pt = 0; pt < 6; ++pt) {
        Bitboard bb = board.pieces(c, static_cast<PieceType>(pt));
        while (bb) {
            int sq = static_cast<int>(popLsb(bb));
            int pstIdx = isBlack ? sq : sq ^ 56;
            score += kMaterial[pt] + (*kPSTs[pt])[pstIdx];
        }
    }
    return score;
}

}  // anonymous namespace

// =============================================================================
// evaluate() — centipawns from side-to-move's POV
// =============================================================================

int Search::evaluate(const Board& board) {
    // If a neural network is loaded, use it for positional evaluation
    if (nn_ && nn_->isLoaded()) {
        return nn_->evaluate(board);
    }
    // Classical fallback: Material + Piece-Square Tables
    int score = scoreSide(board, Colour::WHITE) - scoreSide(board, Colour::BLACK);
    return (board.sideToMove() == Colour::WHITE) ? score : -score;
}

// =============================================================================
// isRepetition() — returns true if position occurred in history or search line
// =============================================================================

bool Search::isRepetition(Key hash) const {
    for (size_t i = 0; i < historyKeys_.size(); ++i) {
        if (historyKeys_[i] == hash) {
            return true;
        }
    }
    return false;
}

// =============================================================================
// scoreMove() — assigns an ordering priority to a move (higher = search first)
// =============================================================================

namespace {

// MVV-LVA lookup: index by PieceType (0=Pawn … 5=King)
constexpr int kMvvLvaVictim[6]   = { 100, 200, 300, 400, 500, 600 };
constexpr int kMvvLvaAttacker[6] = {   1,   2,   3,   4,   5,   6 };

}  // namespace

int Search::scoreMove(const Board& board, const Move& m,
                      const Move& ttMove, int ply) const {
    // 1. TT move — always search first
    if (m == ttMove) return 10'000'000;

    // 2. Captures — score by MVV-LVA (Most Valuable Victim, Least Valuable Attacker)
    Piece victim = board.pieceAt(m.to());
    if (victim != Piece::NONE) {
        int vt = static_cast<int>(typeOf(victim));
        int at = static_cast<int>(typeOf(board.pieceAt(m.from())));
        return 1'000'000 + kMvvLvaVictim[vt] - kMvvLvaAttacker[at];
    }

    // 3. Killer moves — quiet moves that caused cutoffs at this ply
    if (ply < kMaxPly) {
        if (m == killers_[ply][0]) return 900'000;
        if (m == killers_[ply][1]) return 800'000;
    }

    // 4. History heuristic — accumulated score for this from→to pair
    int colour = (board.sideToMove() == Colour::WHITE) ? 0 : 1;
    return history_[colour][static_cast<int>(m.from())][static_cast<int>(m.to())];
}

// =============================================================================
// quiesce() — captures-only search to avoid the horizon effect
// =============================================================================

int Search::quiesce(Board& board, int alpha, int beta, int ply) {
    ++nodes_;

    if (ply >= 64) return evaluate(board);

    bool inCheck = isInCheck(board, board.sideToMove());

    if (inCheck) {
        MoveList evasions;
        generateLegalMoves(board, evasions);
        if (evasions.size() == 0) return Score::matedIn(ply);

        for (size_t i = 0; i < evasions.size(); ++i) {
            Board copy = board;
            copy.makeMove(evasions[i]);
            int score = -quiesce(copy, -beta, -alpha, ply + 1);
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    int standPat = evaluate(board);
    if (standPat >= beta) return beta;
    if (standPat > alpha) alpha = standPat;

    MoveList captures;
    generateCaptures(board, captures);

    for (size_t i = 0; i < captures.size(); ++i) {
        Board copy = board;
        copy.makeMove(captures[i]);
        int score = -quiesce(copy, -beta, -alpha, ply + 1);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

// =============================================================================
// alphaBeta() — core minimax search with alpha-beta pruning and TT
// =============================================================================

int Search::alphaBeta(Board& board, int depth, int alpha, int beta, int ply,
                      std::vector<Move>& pv) {
    ++nodes_;

    if (depth <= 0) return quiesce(board, alpha, beta, ply);
    Key hash = Zobrist::computeHash(board);

    // Repetition detection: if we reached a position that appeared earlier in the game
    // or higher in the search tree, evaluate as a draw (0 centipawns).
    if (ply > 0 && isRepetition(hash)) {
        return 0;
    }

    // TT probe
    TTEntry ttEntry;
    if (tt_.probe(hash, ttEntry) && ttEntry.depth >= depth) {
        if (ttEntry.flag == TTFlag::EXACT) {
            return ttEntry.score;
        } else if (ttEntry.flag == TTFlag::LOWERBOUND && ttEntry.score >= beta) {
            return ttEntry.score;
        } else if (ttEntry.flag == TTFlag::UPPERBOUND && ttEntry.score <= alpha) {
            return ttEntry.score;
        }
    }

    // -------------------------------------------------------------------------
    // Null Move Pruning
    // Reduction R=3: search at depth - 1 - 3 after the null move.
    // Conditions: not in check, not at root (ply > 0), depth >= 4,
    //             and the side to move has at least one non-pawn piece
    //             (avoid zugzwang in pawn endgames).
    // -------------------------------------------------------------------------
    constexpr int R = 3;
    bool inCheck = isInCheck(board, board.sideToMove());

    if (!inCheck && ply > 0 && depth >= 4) {
        Colour us = board.sideToMove();
        Bitboard nonPawnPieces = board.pieces(us, PieceType::KNIGHT)
                               | board.pieces(us, PieceType::BISHOP)
                               | board.pieces(us, PieceType::ROOK)
                               | board.pieces(us, PieceType::QUEEN);

        if (nonPawnPieces) {
            Board nullBoard = board;
            nullBoard.flipSideToMove(); // Pass the turn to opponent

            std::vector<Move> nullPv;
            int nullScore = -alphaBeta(nullBoard, depth - 1 - R, -beta, -beta + 1,
                                       ply + 1, nullPv);

            if (nullScore >= beta) {
                return beta; // Null move cutoff: position is too good, prune!
            }
        }
    }

    MoveList moves;
    generateLegalMoves(board, moves);

    // Move Ordering: if the Transposition Table has a best move for this position,
    Move ttMove = ttEntry.bestMove;
    std::sort(moves.begin(), moves.end(),
        [&](const Move& a, const Move& b) {
            return scoreMove(board, a, ttMove, ply) >
                   scoreMove(board, b, ttMove, ply);
        });


    // Checkmate or stalemate detection
    if (moves.size() == 0) {
        if (isInCheck(board, board.sideToMove())) {
            return Score::matedIn(ply);
        }
        return 0;  // Stalemate
    }

    int bestScore = -Score::INF;
    Move bestMove = moves[0];
    TTFlag flag = TTFlag::UPPERBOUND;

    for (size_t i = 0; i < moves.size(); ++i) {
        Board copy = board;
        copy.makeMove(moves[i]);
        historyKeys_.push_back(hash);

        std::vector<Move> childPv;
        int score;

        // Late Move Reductions (LMR):
        // For quiet, non-killer moves searched after the 3rd move, try a
        // reduced-depth search first. Only re-search at full depth if it
        // raises alpha (i.e. the move turns out to be surprisingly good).
        bool isCapture = (board.pieceAt(moves[i].to()) != Piece::NONE);
        bool isKiller  = (ply < kMaxPly) &&
                         (moves[i] == killers_[ply][0] || moves[i] == killers_[ply][1]);
        bool lmrEligible = (i >= 3) && (depth >= 3) && !inCheck &&
                           !isCapture && !isKiller && !moves[i].isPromotion();

        if (lmrEligible) {
            // Reduced search (depth - 1 - reduction)
            int reduction = 1 + (i >= 6 ? 1 : 0); // Reduce more for very late moves
            score = -alphaBeta(copy, depth - 1 - reduction, -alpha - 1, -alpha,
                               ply + 1, childPv);

            // If it beats alpha, re-search at full depth with full window
            if (score > alpha) {
                childPv.clear();
                score = -alphaBeta(copy, depth - 1, -beta, -alpha, ply + 1, childPv);
            }
        } else {
            score = -alphaBeta(copy, depth - 1, -beta, -alpha, ply + 1, childPv);
        }
        historyKeys_.pop_back();
        if (score > bestScore) {
            bestScore = score;
            bestMove = moves[i];
        }

        if (score > alpha) {
            alpha = score;
            flag = TTFlag::EXACT;

            // Update Principal Variation (PV)
            pv.clear();
            pv.push_back(moves[i]);
            pv.insert(pv.end(), childPv.begin(), childPv.end());
        }

        if (alpha >= beta) {
            flag = TTFlag::LOWERBOUND;
            // Update killer and history tables for quiet moves
            if (board.pieceAt(moves[i].to()) == Piece::NONE) {
                // Shift killers: new killer -> slot 0, old 0 -> slot 1
                if (ply < kMaxPly) {
                    killers_[ply][1] = killers_[ply][0];
                    killers_[ply][0] = moves[i];
                }
                // Increment history for this from->to pair
                int colour = (board.sideToMove() == Colour::WHITE) ? 0 : 1;
                int depthBonus = depth * depth; // Reward deeper cutoffs more
                history_[colour][static_cast<int>(moves[i].from())][static_cast<int>(moves[i].to())] += depthBonus;
            }
            break;
        }
    }

    // TT store: key, bestMove, score, depth, flag
    tt_.store(hash, bestMove, bestScore, depth, flag);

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
}

// =============================================================================
// think() — Iterative deepening search up to maxDepth
// =============================================================================

SearchInfo Search::think(Board& board, int maxDepth, const std::vector<Key>& gameHistory,
                         long long timeLimitMs, const DepthCallback& onDepth) {
    nodes_ = 0;
    historyKeys_ = gameHistory;
    SearchInfo info;
    info.depth = 0;
    info.nodes = 0;

    auto startTime = std::chrono::steady_clock::now();

    // Iterative deepening: search depth 1, then depth 2, up to maxDepth
    for (int depth = 1; depth <= maxDepth; ++depth) {
        std::vector<Move> pv;
        int score = alphaBeta(board, depth, -Score::INF, Score::INF, 0, pv);

        info.depth = depth;
        info.score = score;
        info.nodes = nodes_;

        if (!pv.empty()) {
            info.bestMove = pv[0];
        } else {
            // Fallback: probe TT for the best move found at this root position
            TTEntry entry;
            if (tt_.probe(Zobrist::computeHash(board), entry)) {
                info.bestMove = entry.bestMove;
            }
        }

        if (onDepth) onDepth(info);

        // Check elapsed time after each completed depth iteration
        if (timeLimitMs > 0) {
            auto now = std::chrono::steady_clock::now();
            auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count();

            // If we've used more than 50% of allocated time, the next depth will
            // likely take 3-4x longer and exceed the budget. Stop safely now!
            if (elapsedMs >= timeLimitMs / 2) {
                break;
            }
        }

        // If a forced mate is found, we don't need to search deeper
        if (Score::isMateScore(score) && score > 0) {
            break;
        }
    }

    return info;
}

#include "search.hpp"

#include <array>

#include "movegen.hpp"
#include "zobrist.hpp"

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

const std::array<const std::array<int, 64>*, 6> kPSTs = {
    &kPawnPST, &kKnightPST, &kBishopPST, &kRookPST, &kQueenPST, &kKingPST
};

int scoreSide(const Board& board, Colour c) {
    int score = 0;
    bool isBlack = (c == Colour::BLACK);
    for (int pt = 0; pt < 6; ++pt) {
        Bitboard bb = board.pieces(c, static_cast<PieceType>(pt));
        while (bb) {
            int sq    = static_cast<int>(popLsb(bb));
            int pstIdx = isBlack ? (sq ^ 56) : sq;
            score += kMaterial[pt] + (*kPSTs[pt])[pstIdx];
        }
    }
    return score;
}

} // anonymous namespace

// =============================================================================
// evaluate() — centipawns from side-to-move's POV
// =============================================================================

int Search::evaluate(const Board& board) {
    int score = scoreSide(board, Colour::WHITE)
              - scoreSide(board, Colour::BLACK);
    return (board.sideToMove() == Colour::WHITE) ? score : -score;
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


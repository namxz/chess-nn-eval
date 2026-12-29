#include "../include/evaluate.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iterator>

#include "../include/movegen.hpp"

namespace Eval {
namespace {

// A middlegame/endgame pair packed into one integer, so that both sum in one addition
using Weight = std::int64_t;
constexpr Weight S(int mg, int eg) { return mg * (Weight{1} << 32) + eg; }
constexpr int mgOf(Weight w) { return static_cast<int>((w + (Weight{1} << 31)) >> 32); }
constexpr int egOf(Weight w) { return static_cast<std::int32_t>(static_cast<std::uint64_t>(w)); }

#include "eval_weights.inc"

// The two sinks: the engine sums the weights, the tuner counts how often each is used
struct Sum {
    Weight total{0};
    void add(int param, int count) { total += kWeights[param] * count; }
};

struct Record {
    std::array<int, kParamCount>& coeff;
    void add(int param, int count) { coeff[static_cast<size_t>(param)] += count; }
};

constexpr Bitboard east(Bitboard b) { return (b & ~FILE_H) << 1; }
constexpr Bitboard west(Bitboard b) { return (b & ~FILE_A) >> 1; }

template <Colour Us>
constexpr Bitboard forward(Bitboard b) {
    return Us == Colour::WHITE ? b << 8 : b >> 8;
}

// The squares of b and all those ahead of them
template <Colour Us>
constexpr Bitboard fill(Bitboard b) {
    for (int shift : {8, 16, 32}) b |= Us == Colour::WHITE ? b << shift : b >> shift;
    return b;
}

template <Colour Us>
constexpr Bitboard pawnAttackSet(Bitboard pawns) {
    return forward<Us>(east(pawns) | west(pawns));
}

// Terms of one side, added with the sign of its colour
template <Colour Us, typename Sink>
void evaluateSide(const Board& board, Sink& sink) {
    constexpr Colour Them = flip(Us);
    constexpr int sign = Us == Colour::WHITE ? 1 : -1;
    constexpr int mirror = Us == Colour::WHITE ? 0 : 56;
    auto add = [&](int param, int count) { sink.add(param, sign * count); };

    const Bitboard ours = board.pieces(Us, PieceType::PAWN);
    const Bitboard theirs = board.pieces(Them, PieceType::PAWN);
    const Bitboard occupied = board.occupied();
    const Bitboard king = board.pieces(Us, PieceType::KING);
    const Square kingSquare = lsb(king);

    // Material and piece-square tables
    for (int pt = 0; pt < 6; ++pt) {
        Bitboard bb = board.pieces(Us, static_cast<PieceType>(pt));
        if (pt < 5) add(kMaterial + pt, popcount(bb));
        while (bb) add(kPst + pt * 64 + (static_cast<int>(popLsb(bb)) ^ mirror), 1);
    }

    // Pawn structure
    const Bitboard theirFront = forward<Them>(fill<Them>(theirs));
    const Bitboard behindOwn = forward<Them>(fill<Them>(ours));
    const Bitboard ownFiles = fill<Us>(ours) | fill<Them>(ours);
    add(kDoubled, popcount(ours & behindOwn));
    add(kIsolated, popcount(ours & ~(east(ownFiles) | west(ownFiles))));
    Bitboard passed = ours & ~(theirFront | east(theirFront) | west(theirFront) | behindOwn);
    while (passed) add(kPassed + (rankOf(popLsb(passed)) ^ (mirror >> 3)), 1);

    if (popcount(board.pieces(Us, PieceType::BISHOP)) >= 2) add(kBishopPair, 1);

    // Mobility, rook files and attacks around the enemy king
    const Bitboard area = ~(board.pieces(Us) | pawnAttackSet<Them>(theirs));
    const Square theirKing = lsb(board.pieces(Them, PieceType::KING));
    Bitboard zone = 0;
    if (theirKing != Square::SQ_NONE) {
        zone = kingAttacks(theirKing) | squareBB(theirKing);
        zone |= forward<Them>(zone);
    }
    int attackers = 0;
    int units = 0;

    auto piece = [&](Bitboard attacks, int mobility, int unit) {
        add(mobility + popcount(attacks & area), 1);
        const int hits = popcount(attacks & zone);
        if (hits == 0) return;
        ++attackers;
        units += unit * hits;
    };

    Bitboard bb = board.pieces(Us, PieceType::KNIGHT);
    while (bb) piece(knightAttacks(popLsb(bb)), kKnightMob, 2);
    bb = board.pieces(Us, PieceType::BISHOP);
    while (bb) piece(bishopAttacks(popLsb(bb), occupied), kBishopMob, 2);
    bb = board.pieces(Us, PieceType::ROOK);
    while (bb) {
        const Square s = popLsb(bb);
        piece(rookAttacks(s, occupied), kRookMob, 3);
        const Bitboard file = FILE_A << fileOf(s);
        if (!(ours & file)) add(theirs & file ? kRookHalfOpen : kRookOpen, 1);
    }
    bb = board.pieces(Us, PieceType::QUEEN);
    while (bb) piece(queenAttacks(popLsb(bb), occupied), kQueenMob, 5);

    if (attackers >= 2) add(kKingDanger + std::min(units, kKingDangerSize - 1), 1);

    // Shelter of the own king
    if (king) {
        const Bitboard span = king | east(king) | west(king);
        const int file = fileOf(kingSquare);
        const bool castled = (rankOf(kingSquare) ^ (mirror >> 3)) <= 1 && (file <= 2 || file >= 5);
        if (castled) {
            add(kShieldNear, popcount(ours & forward<Us>(span)));
            add(kShieldFar, popcount(ours & forward<Us>(forward<Us>(span))));
        }
        for (int f = std::max(file - 1, 0); f <= std::min(file + 1, 7); ++f) {
            const Bitboard column = FILE_A << f;
            if (!(ours & column)) add(theirs & column ? kKingHalfOpen : kKingOpen, 1);
        }
    }
}

template <typename Sink>
void evaluateBoard(const Board& board, Sink& sink) {
    evaluateSide<Colour::WHITE>(board, sink);
    evaluateSide<Colour::BLACK>(board, sink);
    sink.add(kTempo, board.sideToMove() == Colour::WHITE ? 1 : -1);
}

int phaseOf(const Board& board) {
    const int phase = popcount(board.pieces(PieceType::KNIGHT) | board.pieces(PieceType::BISHOP)) +
                      2 * popcount(board.pieces(PieceType::ROOK)) +
                      4 * popcount(board.pieces(PieceType::QUEEN));
    return std::min(phase, kMaxPhase);  // Promotions can exceed the opening material
}

// Without pawns, being at most a minor piece ahead rarely wins
bool isDrawish(const Board& board, Colour strong) {
    if (board.pieces(strong, PieceType::PAWN)) return false;
    auto pieces = [&](Colour c) {
        return 3 * popcount(board.pieces(c, PieceType::KNIGHT) | board.pieces(c, PieceType::BISHOP)) +
               5 * popcount(board.pieces(c, PieceType::ROOK)) +
               9 * popcount(board.pieces(c, PieceType::QUEEN));
    };
    return pieces(strong) - pieces(flip(strong)) <= 3;
}

}  // namespace

std::optional<int> bareKingScore(const Board& board) {
    constexpr Bitboard kDarkSquares = 0xAA55AA55AA55AA55;
    constexpr int kWon = 2000;
    constexpr int kMaterial[] = {100, 300, 300, 500, 900};  // A queen is worth the detour
    constexpr int kEdge = 20;    // Per step of the king from the centre, 0 to 6
    constexpr int kCorner = 40;  // Per step towards a corner of the bishop's colour, 0 to 7
    constexpr int kCloser = 10;  // Per step of the kings towards each other, 0 to 6

    const auto isBare = [&](Colour c) {
        const Bitboard king = board.pieces(c, PieceType::KING);
        return king && board.pieces(c) == king;
    };
    const Colour strong = isBare(Colour::BLACK) ? Colour::WHITE : Colour::BLACK;
    const Colour weak = flip(strong);
    const Bitboard strongKing = board.pieces(strong, PieceType::KING);
    if (!isBare(weak) || !strongKing) return std::nullopt;

    const Bitboard knights = board.pieces(strong, PieceType::KNIGHT);
    const Bitboard bishops = board.pieces(strong, PieceType::BISHOP);
    const bool anyEdge = board.pieces(strong, PieceType::ROOK) ||
                         board.pieces(strong, PieceType::QUEEN) ||
                         ((bishops & kDarkSquares) && (bishops & ~kDarkSquares));
    if (!anyEdge && !(bishops && knights) && std::popcount(knights) < 3) {
        if (board.pieces(strong, PieceType::PAWN)) return std::nullopt;
        return 0;
    }

    const int from = std::countr_zero(strongKing);
    const int king = std::countr_zero(board.pieces(weak));
    const int file = king & 7;
    const int rank = king >> 3;
    const int distance = std::max(std::abs((from & 7) - file), std::abs((from >> 3) - rank));

    int score = kWon + kCloser * (7 - distance);
    for (int type = 0; type < 5; ++type) {
        score += kMaterial[type] * std::popcount(board.pieces(strong, static_cast<PieceType>(type)));
    }
    if (anyEdge || !bishops) {
        score += kEdge * (std::max(3 - file, file - 4) + std::max(3 - rank, rank - 4));
    } else {  // Bishop and knight mate only in a corner that the bishop can attack
        const bool dark = bishops & kDarkSquares;
        score += kCorner * std::abs(dark ? 7 - rank - file : rank - file);
    }
    return board.sideToMove() == strong ? score : -score;
}

int evaluate(const Board& board) {
    Sum sum;
    evaluateBoard(board, sum);

    const int phase = phaseOf(board);
    // Truncates towards zero, so mirrored positions score exactly the same
    int score = (mgOf(sum.total) * phase + egOf(sum.total) * (kMaxPhase - phase)) / kMaxPhase;
    if (score != 0 && isDrawish(board, score > 0 ? Colour::WHITE : Colour::BLACK)) {
        score /= kDrawishDivisor;
    }
    return board.sideToMove() == Colour::WHITE ? score : -score;
}

Trace trace(const Board& board) {
    Trace result;
    Record record{result.coeff};
    evaluateBoard(board, record);
    result.phase = phaseOf(board);
    result.drawish = {isDrawish(board, Colour::WHITE), isDrawish(board, Colour::BLACK)};
    return result;
}

int middlegameWeight(int param) { return mgOf(kWeights[param]); }
int endgameWeight(int param) { return egOf(kWeights[param]); }

}  // namespace Eval

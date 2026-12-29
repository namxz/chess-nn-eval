#include "../include/see.hpp"

#include <algorithm>
#include <array>

#include "../include/movegen.hpp"

namespace {

constexpr std::array<int, 6> kValues = {100, 320, 330, 500, 900, 20000};  // By PieceType

int valueOf(PieceType pt) { return kValues[static_cast<size_t>(pt)]; }

// What a pawn gains by promoting to 'pt'
int promotionGain(PieceType pt) { return valueOf(pt) - valueOf(PieceType::PAWN); }

}  // namespace

bool see(const Board& board, Move move, int threshold) {
    if (move.flag() == MoveFlag::KING_CASTLE || move.flag() == MoveFlag::QUEEN_CASTLE) {
        return threshold <= 0;
    }

    const Square from = move.from();
    const Square to = move.to();
    const bool lastRank = rankOf(to) == 0 || rankOf(to) == 7;
    PieceType onSquare = typeOf(board.pieceAt(from));  // The next piece to be taken
    Bitboard occupied = board.occupied() & ~squareBB(from);

    // gain[i] is what the i-th capture of the exchange takes; gain[0] is the move itself
    std::array<int, 32> gain{};
    const PieceType victim = typeOf(board.pieceAt(to));
    if (move.flag() == MoveFlag::EN_PASSANT) {
        gain[0] = valueOf(PieceType::PAWN);
        occupied &= ~squareBB(makeSquare(fileOf(to), rankOf(from)));
    } else if (victim != PieceType::NONE) {
        gain[0] = valueOf(victim);
    }
    if (move.isPromotion()) {
        onSquare = move.promotionPieceType();
        gain[0] += promotionGain(onSquare);
    }

    // The opponent may simply not recapture, or takes one piece and nothing more. The
    // latter bound fails on a last rank, where a recapturing pawn also promotes
    if (gain[0] < threshold) return false;
    if (!lastRank && gain[0] - valueOf(onSquare) >= threshold) return true;

    size_t last = 0;
    Colour side = flip(board.sideToMove());
    while (true) {
        // Looked up anew each time: a capture may uncover a slider behind the capturer
        const Bitboard attackers = attackersTo(board, to, side, occupied) & occupied;
        if (!attackers) break;

        int type = 0;
        while (!(attackers & board.pieces(side, static_cast<PieceType>(type)))) ++type;
        const PieceType attacker = static_cast<PieceType>(type);
        occupied ^= squareBB(lsb(attackers & board.pieces(side, attacker)));

        // The king may only take what nobody defends
        if (attacker == PieceType::KING &&
            (attackersTo(board, to, flip(side), occupied) & occupied)) {
            break;
        }

        gain[++last] = valueOf(onSquare);
        onSquare = attacker;
        if (attacker == PieceType::PAWN && lastRank) {
            gain[last] += promotionGain(PieceType::QUEEN);
            onSquare = PieceType::QUEEN;
        }
        side = flip(side);
    }

    // From the end: each side captures only if that leaves it better off than stopping
    int reply = 0;
    for (size_t i = last; i > 0; --i) reply = std::max(0, gain[i] - reply);
    return gain[0] - reply >= threshold;
}

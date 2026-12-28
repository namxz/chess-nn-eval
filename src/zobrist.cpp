#include "../include/zobrist.hpp"
#include "../include/board.hpp"

namespace Zobrist {

Key computeHash(const Board& board) {
    Key hash = 0ULL;

    // 1. Hash all pieces on the board
    for (int sq = 0; sq < 64; sq++) {
        Square s = static_cast<Square>(sq);
        Piece p = board.pieceAt(s);
        if (p != Piece::NONE) {
            hash ^= pieceKey(p, s);
        }
    }

    // 2. Hash castling rights
    hash ^= castlingKey(board.castlingRights());

    // 3. Hash en-passant square
    Square epSq = board.enPassantSquare();
    if (epSq != Square::SQ_NONE) {
        hash ^= epKey(epSq);
    }

    // 4. Hash side to move (if Black to move, XOR sideKey)
    if (board.sideToMove() == Colour::BLACK) {
        hash ^= sideKey();
    }

    return hash;
}

} // namespace Zobrist

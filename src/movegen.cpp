#include "../include/movegen.hpp"
#include <algorithm>
#include <sstream>

// -----------------------------------------------------------------------------
// Precomputed Attack Tables
// -----------------------------------------------------------------------------

static std::array<Bitboard, 64> KNIGHT_ATTACKS{};
static std::array<Bitboard, 64> KING_ATTACKS{};
static std::array<std::array<Bitboard, 64>, 2> PAWN_ATTACKS{};

static bool g_tablesInitialized = false;

void initAttackTables() {
    if (g_tablesInitialized) return;

    // 1. Precompute Knight Attacks
    for (int sq = 0; sq < 64; sq++) {
        Bitboard b = 0ULL;
        int file = sq & 7;
        int rank = sq >> 3;

        int offsets[8][2] = {
            { 1,  2}, { 2,  1}, { 2, -1}, { 1, -2},
            {-1, -2}, {-2, -1}, {-2,  1}, {-1,  2}
        };

        for (auto& off : offsets) {
            int f = file + off[0];
            int r = rank + off[1];
            if (f >= 0 && f < 8 && r >= 0 && r < 8) {
                b |= (1ULL << (r * 8 + f));
            }
        }
        KNIGHT_ATTACKS[static_cast<size_t>(sq)] = b;
    }

    // 2. Precompute King Attacks
    for (int sq = 0; sq < 64; sq++) {
        Bitboard b = 0ULL;
        int file = sq & 7;
        int rank = sq >> 3;

        for (int df = -1; df <= 1; df++) {
            for (int dr = -1; dr <= 1; dr++) {
                if (df == 0 && dr == 0) continue;
                int f = file + df;
                int r = rank + dr;
                if (f >= 0 && f < 8 && r >= 0 && r < 8) {
                    b |= (1ULL << (r * 8 + f));
                }
            }
        }
        KING_ATTACKS[static_cast<size_t>(sq)] = b;
    }

    // 3. Precompute Pawn Attacks
    for (int sq = 0; sq < 64; sq++) {
        int file = sq & 7;
        int rank = sq >> 3;

        // White Pawns attack diagonally UP (+1 rank)
        Bitboard wAttacks = 0ULL;
        if (rank < 7) {
            if (file > 0) wAttacks |= (1ULL << ((rank + 1) * 8 + (file - 1)));
            if (file < 7) wAttacks |= (1ULL << ((rank + 1) * 8 + (file + 1)));
        }
        PAWN_ATTACKS[0][static_cast<size_t>(sq)] = wAttacks;

        // Black Pawns attack diagonally DOWN (-1 rank)
        Bitboard bAttacks = 0ULL;
        if (rank > 0) {
            if (file > 0) bAttacks |= (1ULL << ((rank - 1) * 8 + (file - 1)));
            if (file < 7) bAttacks |= (1ULL << ((rank - 1) * 8 + (file + 1)));
        }
        PAWN_ATTACKS[1][static_cast<size_t>(sq)] = bAttacks;
    }

    g_tablesInitialized = true;
}

Bitboard pawnAttacks(Colour c, Square s) {
    if (!g_tablesInitialized) initAttackTables();
    return PAWN_ATTACKS[static_cast<size_t>(c)][static_cast<size_t>(s)];
}

Bitboard knightAttacks(Square s) {
    if (!g_tablesInitialized) initAttackTables();
    return KNIGHT_ATTACKS[static_cast<size_t>(s)];
}

Bitboard kingAttacks(Square s) {
    if (!g_tablesInitialized) initAttackTables();
    return KING_ATTACKS[static_cast<size_t>(s)];
}

// -----------------------------------------------------------------------------
// Sliding Piece Attacks (Classical Ray Scanning)
// -----------------------------------------------------------------------------

Bitboard bishopAttacks(Square s, Bitboard occupied) {
    Bitboard attacks = 0ULL;
    int file = fileOf(s);
    int rank = rankOf(s);

    int directions[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (auto& dir : directions) {
        int f = file + dir[0];
        int r = rank + dir[1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            Square target = makeSquare(f, r);
            attacks |= squareBB(target);
            if (testBit(occupied, target)) break; // Ray blocked by piece!
            f += dir[0];
            r += dir[1];
        }
    }
    return attacks;
}

Bitboard rookAttacks(Square s, Bitboard occupied) {
    Bitboard attacks = 0ULL;
    int file = fileOf(s);
    int rank = rankOf(s);

    int directions[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (auto& dir : directions) {
        int f = file + dir[0];
        int r = rank + dir[1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            Square target = makeSquare(f, r);
            attacks |= squareBB(target);
            if (testBit(occupied, target)) break; // Ray blocked by piece!
            f += dir[0];
            r += dir[1];
        }
    }
    return attacks;
}

Bitboard queenAttacks(Square s, Bitboard occupied) {
    return bishopAttacks(s, occupied) | rookAttacks(s, occupied);
}

// -----------------------------------------------------------------------------
// Square Attack Detection
// -----------------------------------------------------------------------------

bool isSquareAttacked(const Board& board, Square s, Colour attacker) {
    if (s == Square::SQ_NONE || attacker == Colour::NONE) return false;

    Bitboard occ = board.occupied();

    // 1. Attacked by enemy Pawns?
    Colour victim = flip(attacker);
    if (pawnAttacks(victim, s) & board.pieces(attacker, PieceType::PAWN)) return true;

    // 2. Attacked by enemy Knights?
    if (knightAttacks(s) & board.pieces(attacker, PieceType::KNIGHT)) return true;

    // 3. Attacked by enemy Kings?
    if (kingAttacks(s) & board.pieces(attacker, PieceType::KING)) return true;

    // 4. Attacked by enemy Bishops or Queens?
    if (bishopAttacks(s, occ) & (board.pieces(attacker, PieceType::BISHOP) | board.pieces(attacker, PieceType::QUEEN))) return true;

    // 5. Attacked by enemy Rooks or Queens?
    if (rookAttacks(s, occ) & (board.pieces(attacker, PieceType::ROOK) | board.pieces(attacker, PieceType::QUEEN))) return true;

    return false;
}

// -----------------------------------------------------------------------------
// Pseudo-Legal Move Generation
// -----------------------------------------------------------------------------

void generatePseudoLegalMoves(const Board& board, MoveList& moveList) {
    Colour us = board.sideToMove();
    Colour them = flip(us);
    Bitboard ourPieces = board.pieces(us);
    Bitboard enemyPieces = board.pieces(them);
    Bitboard occ = board.occupied();
    Bitboard emptySquares = ~occ;

    // 1. Pawn Moves
    Bitboard pawns = board.pieces(us, PieceType::PAWN);
    int pushDir = (us == Colour::WHITE) ? 8 : -8;
    int startRank = (us == Colour::WHITE) ? 1 : 6;
    int promRank = (us == Colour::WHITE) ? 7 : 0;

    while (pawns) {
        Square from = popLsb(pawns);
        int fromRank = rankOf(from);

        // Single push
        Square toPush = static_cast<Square>(static_cast<int>(from) + pushDir);
        if (testBit(emptySquares, toPush)) {
            if (rankOf(toPush) == promRank) {
                moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_QUEEN));
                moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_ROOK));
                moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_BISHOP));
                moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_KNIGHT));
            } else {
                moveList.push_back(Move(from, toPush, MoveFlag::QUIET));
                
                // Double push from starting rank
                if (fromRank == startRank) {
                    Square toDouble = static_cast<Square>(static_cast<int>(toPush) + pushDir);
                    if (testBit(emptySquares, toDouble)) {
                        moveList.push_back(Move(from, toDouble, MoveFlag::DOUBLE_PAWN_PUSH));
                    }
                }
            }
        }

        // Pawn Captures
        Bitboard attacks = pawnAttacks(us, from) & enemyPieces;
        while (attacks) {
            Square toCap = popLsb(attacks);
            if (rankOf(toCap) == promRank) {
                moveList.push_back(Move(from, toCap, MoveFlag::PROMOTION_QUEEN_CAPTURE));
                moveList.push_back(Move(from, toCap, MoveFlag::PROMOTION_ROOK_CAPTURE));
                moveList.push_back(Move(from, toCap, MoveFlag::PROMOTION_BISHOP_CAPTURE));
                moveList.push_back(Move(from, toCap, MoveFlag::PROMOTION_KNIGHT_CAPTURE));
            } else {
                moveList.push_back(Move(from, toCap, MoveFlag::CAPTURE));
            }
        }

        // En Passant Captures
        Square epSq = board.enPassantSquare();
        if (epSq != Square::SQ_NONE) {
            Bitboard epAttacks = pawnAttacks(us, from) & squareBB(epSq);
            if (epAttacks) {
                moveList.push_back(Move(from, epSq, MoveFlag::EN_PASSANT));
            }
        }
    }

    // 2. Knight Moves
    Bitboard knights = board.pieces(us, PieceType::KNIGHT);
    while (knights) {
        Square from = popLsb(knights);
        Bitboard targets = knightAttacks(from) & ~ourPieces;
        while (targets) {
            Square to = popLsb(targets);
            MoveFlag flag = testBit(enemyPieces, to) ? MoveFlag::CAPTURE : MoveFlag::QUIET;
            moveList.push_back(Move(from, to, flag));
        }
    }

    // 3. Bishop Moves
    Bitboard bishops = board.pieces(us, PieceType::BISHOP);
    while (bishops) {
        Square from = popLsb(bishops);
        Bitboard targets = bishopAttacks(from, occ) & ~ourPieces;
        while (targets) {
            Square to = popLsb(targets);
            MoveFlag flag = testBit(enemyPieces, to) ? MoveFlag::CAPTURE : MoveFlag::QUIET;
            moveList.push_back(Move(from, to, flag));
        }
    }

    // 4. Rook Moves
    Bitboard rooks = board.pieces(us, PieceType::ROOK);
    while (rooks) {
        Square from = popLsb(rooks);
        Bitboard targets = rookAttacks(from, occ) & ~ourPieces;
        while (targets) {
            Square to = popLsb(targets);
            MoveFlag flag = testBit(enemyPieces, to) ? MoveFlag::CAPTURE : MoveFlag::QUIET;
            moveList.push_back(Move(from, to, flag));
        }
    }

    // 5. Queen Moves
    Bitboard queens = board.pieces(us, PieceType::QUEEN);
    while (queens) {
        Square from = popLsb(queens);
        Bitboard targets = queenAttacks(from, occ) & ~ourPieces;
        while (targets) {
            Square to = popLsb(targets);
            MoveFlag flag = testBit(enemyPieces, to) ? MoveFlag::CAPTURE : MoveFlag::QUIET;
            moveList.push_back(Move(from, to, flag));
        }
    }

    // 6. King Moves & Castling
    Bitboard king = board.pieces(us, PieceType::KING);
    if (king) {
        Square from = lsb(king);
        Bitboard targets = kingAttacks(from) & ~ourPieces;
        while (targets) {
            Square to = popLsb(targets);
            MoveFlag flag = testBit(enemyPieces, to) ? MoveFlag::CAPTURE : MoveFlag::QUIET;
            moveList.push_back(Move(from, to, flag));
        }

        // Castling
        CastlingRights cr = board.castlingRights();
        if (us == Colour::WHITE && from == Square::SQ_E1) {
            if ((cr & CastlingRights::WHITE_OO) != CastlingRights::NONE &&
                !testBit(occ, Square::SQ_F1) && !testBit(occ, Square::SQ_G1) &&
                !isSquareAttacked(board, Square::SQ_E1, them) &&
                !isSquareAttacked(board, Square::SQ_F1, them) &&
                !isSquareAttacked(board, Square::SQ_G1, them)) {
                moveList.push_back(Move(Square::SQ_E1, Square::SQ_G1, MoveFlag::KING_CASTLE));
            }
            if ((cr & CastlingRights::WHITE_OOO) != CastlingRights::NONE &&
                !testBit(occ, Square::SQ_D1) && !testBit(occ, Square::SQ_C1) && !testBit(occ, Square::SQ_B1) &&
                !isSquareAttacked(board, Square::SQ_E1, them) &&
                !isSquareAttacked(board, Square::SQ_D1, them) &&
                !isSquareAttacked(board, Square::SQ_C1, them)) {
                moveList.push_back(Move(Square::SQ_E1, Square::SQ_C1, MoveFlag::QUEEN_CASTLE));
            }
        } else if (us == Colour::BLACK && from == Square::SQ_E8) {
            if ((cr & CastlingRights::BLACK_OO) != CastlingRights::NONE &&
                !testBit(occ, Square::SQ_F8) && !testBit(occ, Square::SQ_G8) &&
                !isSquareAttacked(board, Square::SQ_E8, them) &&
                !isSquareAttacked(board, Square::SQ_F8, them) &&
                !isSquareAttacked(board, Square::SQ_G8, them)) {
                moveList.push_back(Move(Square::SQ_E8, Square::SQ_G8, MoveFlag::KING_CASTLE));
            }
            if ((cr & CastlingRights::BLACK_OOO) != CastlingRights::NONE &&
                !testBit(occ, Square::SQ_D8) && !testBit(occ, Square::SQ_C8) && !testBit(occ, Square::SQ_B8) &&
                !isSquareAttacked(board, Square::SQ_E8, them) &&
                !isSquareAttacked(board, Square::SQ_D8, them) &&
                !isSquareAttacked(board, Square::SQ_C8, them)) {
                moveList.push_back(Move(Square::SQ_E8, Square::SQ_C8, MoveFlag::QUEEN_CASTLE));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Legal Move Filter & Perft Engine
// -----------------------------------------------------------------------------

void generateLegalMoves(const Board& board, MoveList& moveList) {
    MoveList pseudoMoves;
    generatePseudoLegalMoves(board, pseudoMoves);

    Colour us = board.sideToMove();
    Colour them = flip(us);

    for (size_t i = 0; i < pseudoMoves.size(); i++) {
        Move m = pseudoMoves[i];

        Board tempBoard = board;
        tempBoard.makeMove(m);

        // Update board state via simple position simulation
        // If King is not in check after move, it is legal!
        Bitboard king = tempBoard.pieces(us, PieceType::KING);
        Square kingSq = king ? lsb(king) : Square::SQ_NONE;

        // Verify King is not under attack
        if (kingSq != Square::SQ_NONE && !isSquareAttacked(tempBoard, kingSq, them)) {
            moveList.push_back(m);
        }
    }
}

std::uint64_t perft(Board& board, int depth) {
    if (depth <= 0) return 1ULL;

    MoveList moves;
    generateLegalMoves(board, moves);

    if (depth == 1) return moves.size();

    std::uint64_t nodes = 0;
    for (size_t i = 0; i < moves.size(); i++) {
        Board temp = board;
        temp.makeMove(moves[i]);
        nodes += perft(temp, depth - 1);
    }
    return nodes;
}

// -----------------------------------------------------------------------------
// Search Helpers: Check Detection & Capture Generation
// -----------------------------------------------------------------------------

bool isInCheck(const Board& board, Colour c) {
    Bitboard king = board.pieces(c, PieceType::KING);
    if (!king) return false;
    Square kingSq = lsb(king);
    return isSquareAttacked(board, kingSq, flip(c));
}

void generateCaptures(const Board& board, MoveList& moveList) {
    MoveList legalMoves;
    generateLegalMoves(board, legalMoves);

    for (size_t i = 0; i < legalMoves.size(); ++i) {
        const Move& m = legalMoves[i];
        if (m.isCapture() || m.isPromotion()) {
            moveList.push_back(m);
        }
    }
}


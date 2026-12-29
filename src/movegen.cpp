#include "../include/movegen.hpp"
#include <algorithm>

// -----------------------------------------------------------------------------
// Precomputed Attack Tables
// -----------------------------------------------------------------------------

namespace attack_tables {

std::array<std::array<Bitboard, 64>, 2> pawn{};
std::array<Bitboard, 64> knight{};
std::array<Bitboard, 64> king{};
std::array<Magic, 64> bishop{};
std::array<Magic, 64> rook{};

}  // namespace attack_tables

namespace {

// Multipliers found offline by random search: searching at startup would slow WebAssembly
// clang-format off
constexpr std::array<Bitboard, 64> kBishopMagics = {
    0x8040030244010020ULL, 0x00060252120A0060ULL, 0x0098120052010000ULL, 0x9808208C24004000ULL,
    0x008D104086001602ULL, 0x0502222020800000ULL, 0x08AA00B008290400ULL, 0x0020840041100831ULL,
    0x0000860808012401ULL, 0x4058020424408A04ULL, 0x0000440302060080ULL, 0x0100082040C4202DULL,
    0x04002A0210080088ULL, 0x0250018814400002ULL, 0x0800060990081908ULL, 0x8080008228014400ULL,
    0x4008209222102C00ULL, 0x92200004040C0040ULL, 0x1010024804C11120ULL, 0x0404001802400904ULL,
    0x000886C400A00000ULL, 0x0910800030042002ULL, 0x1904800402082A60ULL, 0x8032020023820800ULL,
    0x0004240060081004ULL, 0x000821062A440102ULL, 0x0024050010044280ULL, 0x0941480000820040ULL,
    0x0262001002005001ULL, 0x2022028040482000ULL, 0x3009020210421000ULL, 0x0002004002084A29ULL,
    0x4402103040421240ULL, 0x1208020340100C00ULL, 0x80020205000A0800ULL, 0x0000200801010050ULL,
    0x00020A8400320020ULL, 0x008A88020020430AULL, 0x881002124A4A8C08ULL, 0x91040C84280A1102ULL,
    0x000110162008508AULL, 0x000080D008001000ULL, 0x0A0D02108A003004ULL, 0x1000242091001800ULL,
    0x0048082100402400ULL, 0x04401020C2800244ULL, 0x222202D204000200ULL, 0x20020400C0801204ULL,
    0x0000880492202401ULL, 0x2C08440208030402ULL, 0x1000020084240400ULL, 0x0200000084040804ULL,
    0x22000805208A0021ULL, 0x0140040448020064ULL, 0x0245080821040840ULL, 0x0002020401120000ULL,
    0x4002010082101700ULL, 0x1829004104108A43ULL, 0x2011B00205420824ULL, 0x0000200010840400ULL,
    0x0802000210060604ULL, 0x1000800420040700ULL, 0x000004100C071411ULL, 0x0008610B06140100ULL
};

constexpr std::array<Bitboard, 64> kRookMagics = {
    0x0180081140008220ULL, 0x124000200010004CULL, 0x2080200188100180ULL, 0x0A80068010000800ULL,
    0x4600220020181054ULL, 0x0100281244000F00ULL, 0x0900010000860044ULL, 0x4100060050208100ULL,
    0x004480052082C000ULL, 0x24AA400040201000ULL, 0x0001004220010090ULL, 0x1000803000801801ULL,
    0x2000800401810801ULL, 0x0006000802001005ULL, 0x0084000114080210ULL, 0x040900150020408AULL,
    0x0108258000400082ULL, 0x8000808020084000ULL, 0x4110008080102000ULL, 0x60002200100A0042ULL,
    0x0098008004010880ULL, 0x0001808004000200ULL, 0x01114C0005080690ULL, 0x000402002040811CULL,
    0x8000400080006092ULL, 0x0040400040201000ULL, 0x1020004100150020ULL, 0x2440080080801000ULL,
    0x1200280080800400ULL, 0x4242000A00100824ULL, 0x0208024400101108ULL, 0x0140041600004093ULL,
    0x40A4604004800180ULL, 0x002200A902004080ULL, 0x0000100080802000ULL, 0x0082801001800800ULL,
    0x0208011009000500ULL, 0x00A2002004040010ULL, 0x0808814254005008ULL, 0x9000084106000084ULL,
    0x0C24400080028028ULL, 0x0200200050084001ULL, 0x4016022080420014ULL, 0xD020420008320020ULL,
    0x4CC8000400808018ULL, 0x04A5000400030008ULL, 0x0401081002140011ULL, 0x06028E5285060004ULL,
    0x10400424800C4280ULL, 0x0040400420008080ULL, 0x5012002041805200ULL, 0x1410610010000900ULL,
    0x2C00080024008080ULL, 0x0201800200040080ULL, 0x0000113028662400ULL, 0x08480400408F0A00ULL,
    0x0004800011026043ULL, 0x02210860C2003082ULL, 0x0481820018214192ULL, 0x1090010028A0D411ULL,
    0x000A00603058045EULL, 0x010500281A0C0081ULL, 0x0022002108880422ULL, 0x00450280440900B2ULL
};
// clang-format on

// Shared attack tables: one entry per relevant blocker set of every square
std::array<Bitboard, 5248> bishopTable{};
std::array<Bitboard, 102400> rookTable{};

constexpr int kBishopDirections[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
constexpr int kRookDirections[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

// Walks each ray up to the first blocker. Too slow for search; only fills the tables
Bitboard rayAttacks(Square s, Bitboard occupied, const int (&directions)[4][2]) {
    Bitboard attacks = 0ULL;
    int file = fileOf(s);
    int rank = rankOf(s);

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

void initMagics(std::array<attack_tables::Magic, 64>& magics,
                const std::array<Bitboard, 64>& multipliers, Bitboard* table,
                const int (&directions)[4][2]) {
    for (int i = 0; i < 64; i++) {
        Square s = static_cast<Square>(i);
        // A blocker on the far edge of a ray changes nothing
        Bitboard edges = ((RANK_1 | RANK_8) & ~(RANK_1 << (8 * rankOf(s)))) |
                         ((FILE_A | FILE_H) & ~(FILE_A << fileOf(s)));

        attack_tables::Magic& m = magics[static_cast<size_t>(i)];
        m.mask = rayAttacks(s, 0ULL, directions) & ~edges;
        m.magic = multipliers[static_cast<size_t>(i)];
        m.attacks = table;
        m.shift = 64 - popcount(m.mask);

        // Carry-Rippler: enumerates every subset of the mask
        Bitboard blockers = 0ULL;
        do {
            table[((blockers & m.mask) * m.magic) >> m.shift] = rayAttacks(s, blockers, directions);
            blockers = (blockers - m.mask) & m.mask;
        } while (blockers);

        table += 1ULL << popcount(m.mask);
    }
}

}  // namespace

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
        attack_tables::knight[static_cast<size_t>(sq)] = b;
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
        attack_tables::king[static_cast<size_t>(sq)] = b;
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
        attack_tables::pawn[0][static_cast<size_t>(sq)] = wAttacks;

        // Black Pawns attack diagonally DOWN (-1 rank)
        Bitboard bAttacks = 0ULL;
        if (rank > 0) {
            if (file > 0) bAttacks |= (1ULL << ((rank - 1) * 8 + (file - 1)));
            if (file < 7) bAttacks |= (1ULL << ((rank - 1) * 8 + (file + 1)));
        }
        attack_tables::pawn[1][static_cast<size_t>(sq)] = bAttacks;
    }

    // 4. Precompute Sliding Piece Attacks
    initMagics(attack_tables::bishop, kBishopMagics, bishopTable.data(), kBishopDirections);
    initMagics(attack_tables::rook, kRookMagics, rookTable.data(), kRookDirections);

    g_tablesInitialized = true;
}

// -----------------------------------------------------------------------------
// Square Attack Detection
// -----------------------------------------------------------------------------

// Pieces of 'attacker' that attack 's' when sliders are blocked by 'occupied'
Bitboard attackersTo(const Board& board, Square s, Colour attacker, Bitboard occupied) {
    Bitboard queens = board.pieces(attacker, PieceType::QUEEN);

    return (pawnAttacks(flip(attacker), s) & board.pieces(attacker, PieceType::PAWN)) |
           (knightAttacks(s) & board.pieces(attacker, PieceType::KNIGHT)) |
           (kingAttacks(s) & board.pieces(attacker, PieceType::KING)) |
           (bishopAttacks(s, occupied) & (board.pieces(attacker, PieceType::BISHOP) | queens)) |
           (rookAttacks(s, occupied) & (board.pieces(attacker, PieceType::ROOK) | queens));
}

bool isSquareAttacked(const Board& board, Square s, Colour attacker, Bitboard occupied) {
    if (s == Square::SQ_NONE || attacker == Colour::NONE) return false;
    return attackersTo(board, s, attacker, occupied) != 0;
}

bool isSquareAttacked(const Board& board, Square s, Colour attacker) {
    return isSquareAttacked(board, s, attacker, board.occupied());
}

// -----------------------------------------------------------------------------
// Check and Pin Detection
// -----------------------------------------------------------------------------

namespace {

// Squares strictly between two squares on a shared line; empty if they share none
Bitboard between(Square a, Square b) {
    if (rookAttacks(a, 0ULL) & squareBB(b)) {
        return rookAttacks(a, squareBB(b)) & rookAttacks(b, squareBB(a));
    }
    if (bishopAttacks(a, 0ULL) & squareBB(b)) {
        return bishopAttacks(a, squareBB(b)) & bishopAttacks(b, squareBB(a));
    }
    return 0ULL;
}

// What the side to move must respect so that its king is not left in check.
// Computed once per position, so no move has to be tried on a copy of the board
struct Legality {
    Square king;
    Bitboard checkMask;               // Where a non-king move must land
    Bitboard pinned = 0ULL;
    std::array<Bitboard, 64> pinRay;  // Set for pinned squares only

    Legality(const Board& board, Square kingSq) : king(kingSq) {
        Colour us = board.sideToMove();
        Colour them = flip(us);
        Bitboard occ = board.occupied();

        // One checker: capture or block it. Two: only the king can move
        Bitboard checkers = attackersTo(board, king, them, occ);
        if (!checkers) {
            checkMask = ~0ULL;
        } else if (popcount(checkers) == 1) {
            checkMask = checkers | between(king, lsb(checkers));
        } else {
            checkMask = 0ULL;
        }

        // A sniper is an enemy slider aimed at the king; a lone piece of ours in the way is pinned
        Bitboard queens = board.pieces(them, PieceType::QUEEN);
        Bitboard snipers =
            (bishopAttacks(king, 0ULL) & (board.pieces(them, PieceType::BISHOP) | queens)) |
            (rookAttacks(king, 0ULL) & (board.pieces(them, PieceType::ROOK) | queens));
        while (snipers) {
            Square sniper = popLsb(snipers);
            Bitboard ray = between(king, sniper);
            Bitboard blockers = ray & occ;
            if (popcount(blockers) == 1 && (blockers & board.pieces(us))) {
                pinned |= blockers;
                pinRay[static_cast<size_t>(lsb(blockers))] = ray | squareBB(sniper);
            }
        }
    }

    // Legal destinations of the non-king piece on 'from' (en passant excepted)
    Bitboard targets(Square from) const {
        if (!(pinned & squareBB(from))) return checkMask;
        return checkMask & pinRay[static_cast<size_t>(from)];
    }
};

// En passant empties two squares at once, which can expose the king along a rank,
// so test the occupancy the capture would leave behind
bool isEnPassantLegal(const Board& board, Square king, Square from, Square to) {
    Bitboard captured = squareBB(makeSquare(fileOf(to), rankOf(from)));
    Bitboard occ = (board.occupied() & ~(squareBB(from) | captured)) | squareBB(to);
    return !(attackersTo(board, king, flip(board.sideToMove()), occ) & ~captured);
}

// -----------------------------------------------------------------------------
// Move Generation
// -----------------------------------------------------------------------------

// Shared by all generators so that they emit moves in the same order.
// 'legality' is null for pseudo-legal moves; 'tacticalOnly' keeps captures and promotions
void generateMoves(const Board& board, MoveList& moveList, const Legality* legality,
                   bool tacticalOnly) {
    Colour us = board.sideToMove();
    Colour them = flip(us);
    Bitboard ourPieces = board.pieces(us);
    Bitboard enemyPieces = board.pieces(them);
    Bitboard occ = board.occupied();
    Bitboard emptySquares = ~occ;
    Bitboard pieceTargets = tacticalOnly ? enemyPieces : ~ourPieces;

    auto allowedFrom = [legality](Square from) {
        return legality ? legality->targets(from) : ~0ULL;
    };
    auto addPieceMoves = [&](Square from, Bitboard targets) {
        while (targets) {
            Square to = popLsb(targets);
            MoveFlag flag = testBit(enemyPieces, to) ? MoveFlag::CAPTURE : MoveFlag::QUIET;
            moveList.push_back(Move(from, to, flag));
        }
    };

    // 1. Pawn Moves
    Bitboard pawns = board.pieces(us, PieceType::PAWN);
    int pushDir = (us == Colour::WHITE) ? 8 : -8;
    int startRank = (us == Colour::WHITE) ? 1 : 6;
    int promRank = (us == Colour::WHITE) ? 7 : 0;

    while (pawns) {
        Square from = popLsb(pawns);
        int fromRank = rankOf(from);
        Bitboard allowed = allowedFrom(from);

        // Single push
        Square toPush = static_cast<Square>(static_cast<int>(from) + pushDir);
        if (testBit(emptySquares, toPush)) {
            if (rankOf(toPush) == promRank) {
                if (testBit(allowed, toPush)) {
                    moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_QUEEN));
                    moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_ROOK));
                    moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_BISHOP));
                    moveList.push_back(Move(from, toPush, MoveFlag::PROMOTION_KNIGHT));
                }
            } else if (!tacticalOnly) {
                if (testBit(allowed, toPush)) {
                    moveList.push_back(Move(from, toPush, MoveFlag::QUIET));
                }

                // Double push from starting rank (may block a check the single push cannot)
                if (fromRank == startRank) {
                    Square toDouble = static_cast<Square>(static_cast<int>(toPush) + pushDir);
                    if (testBit(emptySquares & allowed, toDouble)) {
                        moveList.push_back(Move(from, toDouble, MoveFlag::DOUBLE_PAWN_PUSH));
                    }
                }
            }
        }

        // Pawn Captures
        Bitboard attacks = pawnAttacks(us, from) & enemyPieces & allowed;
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
            if (epAttacks && (!legality || isEnPassantLegal(board, legality->king, from, epSq))) {
                moveList.push_back(Move(from, epSq, MoveFlag::EN_PASSANT));
            }
        }
    }

    // 2. Knight Moves
    Bitboard knights = board.pieces(us, PieceType::KNIGHT);
    while (knights) {
        Square from = popLsb(knights);
        addPieceMoves(from, knightAttacks(from) & pieceTargets & allowedFrom(from));
    }

    // 3. Bishop Moves
    Bitboard bishops = board.pieces(us, PieceType::BISHOP);
    while (bishops) {
        Square from = popLsb(bishops);
        addPieceMoves(from, bishopAttacks(from, occ) & pieceTargets & allowedFrom(from));
    }

    // 4. Rook Moves
    Bitboard rooks = board.pieces(us, PieceType::ROOK);
    while (rooks) {
        Square from = popLsb(rooks);
        addPieceMoves(from, rookAttacks(from, occ) & pieceTargets & allowedFrom(from));
    }

    // 5. Queen Moves
    Bitboard queens = board.pieces(us, PieceType::QUEEN);
    while (queens) {
        Square from = popLsb(queens);
        addPieceMoves(from, queenAttacks(from, occ) & pieceTargets & allowedFrom(from));
    }

    // 6. King Moves & Castling
    Bitboard king = board.pieces(us, PieceType::KING);
    if (king) {
        Square from = lsb(king);
        Bitboard targets = kingAttacks(from) & pieceTargets;
        if (legality) {
            // The king is lifted off the board so that it cannot hide behind itself
            Bitboard candidates = targets;
            while (candidates) {
                Square to = popLsb(candidates);
                if (isSquareAttacked(board, to, them, occ ^ squareBB(from))) clearBit(targets, to);
            }
        }
        addPieceMoves(from, targets);

        if (tacticalOnly) return;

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

// A side without a king has no legal moves
void generateLegal(const Board& board, MoveList& moveList, bool tacticalOnly) {
    Bitboard king = board.pieces(board.sideToMove(), PieceType::KING);
    if (!king) return;

    Legality legality(board, lsb(king));
    generateMoves(board, moveList, &legality, tacticalOnly);
}

}  // namespace

CheckDetector::CheckDetector(const Board& board) : board_(board) {
    const Colour us = board.sideToMove();
    const Bitboard kings = board.pieces(flip(us), PieceType::KING);
    if (!kings) return;
    const Square king = lsb(kings);
    const Bitboard occupied = board.occupied();

    const Bitboard diagonal = bishopAttacks(king, occupied);
    const Bitboard straight = rookAttacks(king, occupied);
    from_ = {pawnAttacks(flip(us), king), knightAttacks(king), diagonal, straight,
             diagonal | straight, 0ULL};

    const Bitboard queens = board.pieces(us, PieceType::QUEEN);
    Bitboard snipers = (bishopAttacks(king, 0ULL) & (board.pieces(us, PieceType::BISHOP) | queens)) |
                       (rookAttacks(king, 0ULL) & (board.pieces(us, PieceType::ROOK) | queens));
    while (snipers) {
        const Bitboard blockers = between(king, popLsb(snipers)) & occupied;
        if (popcount(blockers) == 1) shields_ |= blockers & board.pieces(us);
    }
}

bool CheckDetector::givesCheck(Move m) const {
    const bool plain = m.flag() == MoveFlag::QUIET || m.flag() == MoveFlag::DOUBLE_PAWN_PUSH ||
                       m.flag() == MoveFlag::CAPTURE;
    if (plain) {
        const auto type = static_cast<size_t>(typeOf(board_.pieceAt(m.from())));
        if (testBit(from_[type], m.to())) return true;
        if (!testBit(shields_, m.from())) return false;
    }
    // A shield may still move along its line. Castling, promotions and en passant are rare
    Board after = board_;
    after.makeMove(m);
    return isInCheck(after, after.sideToMove());
}

void generatePseudoLegalMoves(const Board& board, MoveList& moveList) {
    generateMoves(board, moveList, nullptr, false);
}

void generateLegalMoves(const Board& board, MoveList& moveList) {
    generateLegal(board, moveList, false);
}

// -----------------------------------------------------------------------------
// Perft Engine
// -----------------------------------------------------------------------------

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
    generateLegal(board, moveList, true);
}

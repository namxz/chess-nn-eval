#include "../include/zobrist.hpp"
#include "../include/board.hpp"
#include <array>
#include <random>

namespace Zobrist {

static std::array<std::array<Key, 64>, 12> PIECE_KEYS{};
static std::array<Key, 16> CASTLING_KEYS{};
static std::array<Key, 64> EP_KEYS{};
static Key SIDE_KEY{0};

static bool g_keysInitialized = false;

void initKeys() {
    if (g_keysInitialized) return;

    // Use a fixed seed PRNG so Zobrist keys are 100% deterministic across runs
    std::mt19937_64 rng(1070372ULL);

    for (int p = 0; p < 12; p++) {
        for (int sq = 0; sq < 64; sq++) {
            PIECE_KEYS[static_cast<size_t>(p)][static_cast<size_t>(sq)] = rng();
        }
    }

    for (int c = 0; c < 16; c++) {
        CASTLING_KEYS[static_cast<size_t>(c)] = rng();
    }

    for (int sq = 0; sq < 64; sq++) {
        EP_KEYS[static_cast<size_t>(sq)] = rng();
    }

    SIDE_KEY = rng();

    g_keysInitialized = true;
}

Key pieceKey(Piece p, Square s) {
    if (!g_keysInitialized) initKeys();
    if (p == Piece::NONE || s == Square::SQ_NONE) return 0ULL;
    return PIECE_KEYS[static_cast<size_t>(p)][static_cast<size_t>(s)];
}

Key castlingKey(CastlingRights cr) {
    if (!g_keysInitialized) initKeys();
    return CASTLING_KEYS[static_cast<size_t>(cr)];
}

Key epKey(Square s) {
    if (!g_keysInitialized) initKeys();
    if (s == Square::SQ_NONE) return 0ULL;
    return EP_KEYS[static_cast<size_t>(s)];
}

Key sideKey() {
    if (!g_keysInitialized) initKeys();
    return SIDE_KEY;
}

Key computeHash(const Board& board) {
    if (!g_keysInitialized) initKeys();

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

#pragma once

#include <cstdint>
#include "types.hpp"

class Board;

using Key = std::uint64_t;

namespace Zobrist {

// Initializes random 64-bit keys at engine startup
void initKeys();

// Retrieve keys for specific state elements
Key pieceKey(Piece p, Square s);
Key castlingKey(CastlingRights cr);
Key epKey(Square s);
Key sideKey();

// Calculates the full 64-bit Zobrist hash of any given board state from scratch
Key computeHash(const Board& board);

}

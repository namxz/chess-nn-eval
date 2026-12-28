#pragma once

#include "board.hpp"
#include "move.hpp"

// Static exchange evaluation: true if the exchange that 'move' starts on its target
// square wins at least 'threshold' centipawns of material, when both sides take with
// their least valuable piece first and may stop at any time. Pins are ignored
bool see(const Board& board, Move move, int threshold);

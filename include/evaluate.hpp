#pragma once

#include <array>
#include <optional>

#include "board.hpp"

// =============================================================================
// Hand-made evaluation, used when no network is loaded
// Every term is a middlegame/endgame weight pair, blended by the material left
// =============================================================================

namespace Eval {

// Centipawns for the side to move
int evaluate(const Board& board);

// The same if one side has only its king left: 0 if the other cannot force mate, else a won
// score that grows as the king is driven to where it can be mated. Nothing for any other
// position, or if a pawn has to promote first. It goes before a network's evaluation too,
// as such positions are too rare in games to be learnt
std::optional<int> bareKingScore(const Board& board);

// -----------------------------------------------------------------------------
// Weight layout, shared with the tuning tool
// -----------------------------------------------------------------------------

inline constexpr int kMaterial     = 0;                   // Pawn to queen
inline constexpr int kPst          = kMaterial + 5;       // 6 pieces x 64 squares, a1 first
inline constexpr int kBishopPair   = kPst + 6 * 64;
inline constexpr int kDoubled      = kBishopPair + 1;
inline constexpr int kIsolated     = kDoubled + 1;
inline constexpr int kPassed       = kIsolated + 1;       // By rank, from the pawn's side
inline constexpr int kKnightMob    = kPassed + 8;         // By number of squares
inline constexpr int kBishopMob    = kKnightMob + 9;
inline constexpr int kRookMob      = kBishopMob + 14;
inline constexpr int kQueenMob     = kRookMob + 15;
inline constexpr int kRookOpen     = kQueenMob + 28;
inline constexpr int kRookHalfOpen = kRookOpen + 1;
inline constexpr int kShieldNear   = kRookHalfOpen + 1;   // Pawns one rank ahead of the king
inline constexpr int kShieldFar    = kShieldNear + 1;     // Two ranks ahead
inline constexpr int kKingOpen     = kShieldFar + 1;      // Files at the king without pawns
inline constexpr int kKingHalfOpen = kKingOpen + 1;       // ... without own pawns only
inline constexpr int kKingDanger   = kKingHalfOpen + 1;   // By attack units, two or more attackers
inline constexpr int kKingDangerSize = 32;
inline constexpr int kTempo        = kKingDanger + kKingDangerSize;
inline constexpr int kParamCount   = kTempo + 1;

inline constexpr int kMaxPhase = 24;       // N = B = 1, R = 2, Q = 4
inline constexpr int kDrawishDivisor = 8;  // For a side that can hardly win

// What the evaluation of a position is made of, all from White's point of view.
// The score is the blend of the weights times coeff, divided by kDrawishDivisor if
// the side it favours is drawish, then turned to the side to move
struct Trace {
    std::array<int, kParamCount> coeff{};
    int phase{0};
    std::array<bool, 2> drawish{};  // White, Black
};

Trace trace(const Board& board);

// The pair for one parameter
int middlegameWeight(int param);
int endgameWeight(int param);

}  // namespace Eval

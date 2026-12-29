#pragma once

#include <array>
#include <iosfwd>
#include <string_view>

// =============================================================================
// Benchmark
// Searches fixed positions to a fixed depth with the classical evaluation. The
// node total is a fingerprint of the search: a refactor must not change it.
// =============================================================================

// Chosen so that a Release build finishes in a few seconds
inline constexpr int kDefaultBenchDepth = 8;

// Changing this list changes the fingerprint
inline constexpr std::array<const char*, 16> kBenchPositions = {
    // Openings and middlegames
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 9",
    // Tactics
    "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1",
    "r1b2rk1/2q1b1pp/p2ppn2/1p6/3QP3/1BN1B3/PPP3PP/R4RK1 w - - 0 1",
    "1nk1r1r1/pp2n1pp/4p3/q2pPp1N/b1pP1P2/B1P2R2/2P1B1PP/R2Q2K1 w - - 0 1",
    // In check
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbqkbnr/ppp2ppp/3p4/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 1 3",
    // Near promotion
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1",
    // Endgames: pawns, rooks, minor pieces, long without progress
    "8/5pk1/6p1/7p/7P/5PK1/6P1/8 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "1r4k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "8/5k2/4bp2/6p1/3N4/5PK1/6P1/8 w - - 0 1",
    "8/8/3k4/r7/8/3K4/3Q4/8 w - - 90 120",
};

struct BenchResult {
    long long nodes;
    long long elapsedMs;  // Time spent searching
};

// Prints one line per position, then the time and "<nodes> nodes <nps> nps"
BenchResult runBench(int depth, std::ostream& out);

// The depth written in 'text', or the default if it is not a positive integer
int parseBenchDepth(std::string_view text);

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>

// =============================================================================
// Keeps the quiet positions of training data prepared by nn-core-numpy: a folder
// with indices.npy (uint16, rows x 32) and score.npy (int16, rows)
// =============================================================================

namespace quiet {

// One position: piece * 64 + square for every piece, the side to move as White
// (PNBRQK = 0..5, the opponent's 6..11). The first value of 768 or more ends it
constexpr size_t kMaxPieces = 32;
using Row = std::array<uint16_t, kMaxPieces>;

// Rows that are filtered and written in one go
constexpr size_t kBlockRows = size_t{1} << 18;

// A legal position that is not in check and has no promotion and no capture that
// wins material. A row holds no en passant square, so such a capture is not seen
bool isQuiet(const Row& row);

struct Counts {
    size_t rows;
    size_t kept;
};

// Writes the quiet rows of 'in', unchanged and in order, to the existing folder
// 'out'. Throws std::exception with a message for bad input and failed writes;
// the output files get their names only once both are complete
Counts filter(const std::filesystem::path& in, const std::filesystem::path& out,
              unsigned threads);

}  // namespace quiet

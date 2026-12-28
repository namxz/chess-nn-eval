#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "board.hpp"

// =============================================================================
// Neural Network Evaluator Architecture & Weights Specification
//
// Input:  K x 768 features (king zone x 12 piece types x 64 squares), seen once by
//         each side: its own pieces come first, and Black's view flips the board
//         (square ^ 56). In version 3 a view whose own king is on files a-d also
//         mirrors the files (square ^ 7), and the king's square then picks one of
//         K zones: table[rank * 4 + file - 4], ranks and files counted from 0
// Hidden: H neurons per side ("accumulator"), one layer shared by both
// Output: [side to move, opponent] (2H) -> squared clipped ReLU -> centipawns
//         from the side to move's point of view, with one of O sets of output
//         weights chosen by the number of pieces: min(O - 1, (pieces - 2) / 4)
//
// weights.bin (little-endian) starts with magic and version
//   version 2 (H = 256, K = 1, no mirroring, O = 1): float32 L1 weights (a row of
//     256 per feature), L1 biases, 512 L2 weights and the L2 bias. The L2 weights
//     and bias are in centipawns. They are quantised to integers on load
//   version 3: uint32 H (256 or 512), K, O, 32 bytes of zone table, then the
//     integers themselves: int16 L1 weights [K * 768][H], int16 L1 biases [H],
//     int16 L2 weights [O][2H], int32 L2 biases [O]
// =============================================================================

namespace NN {

constexpr uint32_t MAGIC_HEADER    = 0x4E4E4556; // ASCII "NNEV"
constexpr uint32_t WEIGHTS_VERSION = 2;
constexpr uint32_t BUCKETED_VERSION = 3;

constexpr size_t INPUT_FEATURES = 768; // 12 pieces * 64 squares
constexpr size_t HIDDEN_NEURONS = 256; // Accumulator width, per side
constexpr size_t L2_INPUTS      = 2 * HIDDEN_NEURONS;
constexpr size_t OUTPUT_NEURONS = 1;   // Scalar score

// Limits of version 3; its width is HIDDEN_NEURONS or MAX_HIDDEN
constexpr size_t MAX_HIDDEN       = 512;
constexpr size_t MAX_ZONES        = 16;
constexpr size_t MAX_BUCKETS      = 8;
constexpr size_t ZONE_TABLE_SIZE  = 32;  // King on files e-h, any rank

// Exact byte size of a weights file: magic, version, then both dense layers
constexpr size_t WEIGHTS_FILE_SIZE =
    2 * sizeof(uint32_t) +
    sizeof(float) * (INPUT_FEATURES * HIDDEN_NEURONS + HIDDEN_NEURONS +
                     L2_INPUTS * OUTPUT_NEURONS + OUTPUT_NEURONS);

enum class LoadResult { OK, BAD_SIZE, BAD_MAGIC, BAD_VERSION, BAD_VALUE };

// Helper: converts a piece and square into a feature index in range [0, 767]
constexpr size_t featureIndex(Piece p, Square s) {
    return static_cast<size_t>(p) * 64 + static_cast<size_t>(s);
}

// The hidden layer of one side's view and the position it was computed for
struct AccumulatorEntry {
    alignas(32) std::array<int16_t, MAX_HIDDEN> values;
    std::array<Bitboard, 12> pieces;
    bool computed{false};
};

// One entry per view, mirroring and king zone: the last position each was used for,
// updated by the pieces that differ in the next one, so a king that changes zone
// needs no special refresh. Only valid for the weights that filled it: clear
// 'computed' when they may have changed
struct Accumulator {
    std::vector<AccumulatorEntry> entries;
    bool computed{false};
};

class Network {
public:
    Network() = default;

    // Loads weights from a buffer with the weights.bin layout (any alignment).
    // NaN and infinite weights are rejected (BAD_VALUE); weights beyond the integer
    // range saturate. On failure the network keeps whatever state it had before.
    LoadResult loadFromMemory(const void* data, size_t size);

    // Native only: reads a weights file, reports the outcome on the console and
    // returns true if successfully loaded.
    bool load(const std::string& path);

    // Checks if valid weights are loaded and ready for inference
    bool isLoaded() const { return isLoaded_; }

    // Evaluates a board position from the perspective of the side to move (centipawns)
    int evaluate(const Board& board) const;

    // Same score, but cheaper when the accumulator holds a similar position
    int evaluate(const Board& board, Accumulator& accumulator) const;

    // Feature extraction: returns indices of all active (value = 1) input features
    void extractFeatures(const Board& board, std::vector<size_t>& activeFeatures) const;

private:
    bool isLoaded_{false};
    bool narrow_{true};  // All |L2 weights| <= 127, so v * w2 fits in int16
    bool mirror_{false};  // Version 3: mirror by the own king and use its zone
    size_t hidden_{HIDDEN_NEURONS};
    size_t zones_{1};
    size_t buckets_{1};
    std::array<uint8_t, ZONE_TABLE_SIZE> zoneTable_{};

    // Layer 1, scaled by 255
    std::vector<int16_t> l1Weights_;  // zones_ * 768 rows of hidden_
    std::vector<int16_t> l1Biases_;

    // Layer 2: weights scaled by 64, biases by 255 * 64 (both per 400 centipawns)
    std::vector<int16_t> l2Weights_;  // buckets_ rows of 2 * hidden_
    std::vector<int32_t> l2Biases_;

    LoadResult loadBucketed(const unsigned char* bytes, size_t size);
    void finishLoading();

    template <size_t H>
    const int16_t* update(Accumulator& accumulator, const std::array<Bitboard, 12>& pieces,
                          Bitboard occupied, int view) const;
    template <size_t H>
    int forward(const Board& board, Accumulator& accumulator) const;
};

} // namespace NN

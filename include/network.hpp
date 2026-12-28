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
// Input:  768 features (12 piece types x 64 squares), seen once by each side: its
//         own pieces come first, and Black's view flips the board (square ^ 56)
// Hidden: 256 neurons per side ("accumulator"), one layer shared by both
// Output: [side to move, opponent] (512) -> squared clipped ReLU -> centipawns
//         from the side to move's point of view
//
// weights.bin (version 2, little-endian): magic, version, then float32 L1 weights
// (a row of 256 per feature), L1 biases, 512 L2 weights and the L2 bias. The L2
// weights and bias are in centipawns. They are quantised to integers on load
// =============================================================================

namespace NN {

constexpr uint32_t MAGIC_HEADER    = 0x4E4E4556; // ASCII "NNEV"
constexpr uint32_t WEIGHTS_VERSION = 2;

constexpr size_t INPUT_FEATURES = 768; // 12 pieces * 64 squares
constexpr size_t HIDDEN_NEURONS = 256; // Accumulator width, per side
constexpr size_t L2_INPUTS      = 2 * HIDDEN_NEURONS;
constexpr size_t OUTPUT_NEURONS = 1;   // Scalar score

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

// Hidden layer of the last position evaluated with it, updated by the pieces that
// differ in the next one. Only valid for the weights that filled it: clear
// 'computed' when they may have changed
struct Accumulator {
    alignas(32) std::array<std::array<int16_t, HIDDEN_NEURONS>, 2> values;  // White, Black view
    std::array<Bitboard, 12> pieces;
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

    // Layer 1, scaled by 255
    alignas(32) std::array<int16_t, INPUT_FEATURES * HIDDEN_NEURONS> l1Weights_{};
    alignas(32) std::array<int16_t, HIDDEN_NEURONS> l1Biases_{};

    // Layer 2: weights scaled by 64, bias by 255 * 64 (both per 400 centipawns)
    alignas(32) std::array<int16_t, L2_INPUTS * OUTPUT_NEURONS> l2Weights_{};
    int32_t l2Bias_{0};

    void update(Accumulator& accumulator, const Board& board) const;
};

} // namespace NN

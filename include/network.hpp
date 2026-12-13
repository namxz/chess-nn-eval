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
// Input Layer:  768 features (12 piece types x 64 squares)
// Hidden Layer: 128 neurons (ReLU activation: max(0, x))
// Output Layer: 1 neuron (linear scalar: centipawns from side-to-move's POV)
// =============================================================================

namespace NN {

constexpr uint32_t MAGIC_HEADER    = 0x4E4E4556; // ASCII "NNEV"
constexpr uint32_t WEIGHTS_VERSION = 1;

constexpr size_t INPUT_FEATURES = 768; // 12 pieces * 64 squares
constexpr size_t HIDDEN_NEURONS = 128; // First dense layer width
constexpr size_t OUTPUT_NEURONS = 1;   // Scalar score

// Exact byte size of a weights file: magic, version, then both dense layers
constexpr size_t WEIGHTS_FILE_SIZE =
    2 * sizeof(uint32_t) +
    sizeof(float) * (INPUT_FEATURES * HIDDEN_NEURONS + HIDDEN_NEURONS +
                     HIDDEN_NEURONS * OUTPUT_NEURONS + OUTPUT_NEURONS);

enum class LoadResult { OK, BAD_SIZE, BAD_MAGIC, BAD_VERSION, BAD_VALUE };

// Helper: converts a piece and square into a feature index in range [0, 767]
constexpr size_t featureIndex(Piece p, Square s) {
    return static_cast<size_t>(p) * 64 + static_cast<size_t>(s);
}

class Network {
public:
    Network() = default;

    // Loads weights from a buffer with the weights.bin layout (any alignment).
    // NaN and infinite weights are rejected (BAD_VALUE).
    // On failure the network keeps whatever state it had before.
    LoadResult loadFromMemory(const void* data, size_t size);

    // Native only: reads a weights file, reports the outcome on the console and
    // returns true if successfully loaded.
    bool load(const std::string& path);

    // Checks if valid weights are loaded and ready for inference
    bool isLoaded() const { return isLoaded_; }

    // Evaluates a board position from the perspective of the side to move (centipawns)
    int evaluate(const Board& board) const;

    // Feature extraction: returns indices of all active (value = 1) input features
    void extractFeatures(const Board& board, std::vector<size_t>& activeFeatures) const;

private:
    bool isLoaded_{false};

    // Layer 1: [INPUT_FEATURES x HIDDEN_NEURONS] weights + [HIDDEN_NEURONS] biases
    std::array<float, INPUT_FEATURES * HIDDEN_NEURONS> l1Weights_{};
    std::array<float, HIDDEN_NEURONS> l1Biases_{};

    // Layer 2: [HIDDEN_NEURONS x OUTPUT_NEURONS] weights + [OUTPUT_NEURONS] bias
    std::array<float, HIDDEN_NEURONS * OUTPUT_NEURONS> l2Weights_{};
    float l2Bias_{0.0f};
};

} // namespace NN

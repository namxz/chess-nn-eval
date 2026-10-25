#include "../../include/network.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

namespace NN {

// =============================================================================
// Feature Extraction: Populates vector with indices of pieces on the board
// =============================================================================

void Network::extractFeatures(const Board& board, std::vector<size_t>& activeFeatures) const {
    activeFeatures.clear();
    activeFeatures.reserve(32); // Max 32 pieces in any legal chess game

    for (int c = 0; c < 2; ++c) {
        Colour colour = static_cast<Colour>(c);
        for (int pt = 0; pt < 6; ++pt) {
            PieceType pieceType = static_cast<PieceType>(pt);
            Piece piece = makePiece(colour, pieceType);

            Bitboard bb = board.pieces(colour, pieceType);
            while (bb) {
                Square sq = popLsb(bb);
                activeFeatures.push_back(featureIndex(piece, sq));
            }
        }
    }
}

// =============================================================================
// Forward Pass: Input (sparse) -> Hidden (ReLU) -> Output (centipawns)
// =============================================================================

int Network::evaluate(const Board& board) const {
    if (!isLoaded_) return 0;

    // 1. Gather active piece-square features
    std::vector<size_t> activeFeatures;
    extractFeatures(board, activeFeatures);

    // 2. Initialize hidden layer activations with Layer 1 biases
    std::array<float, HIDDEN_NEURONS> hidden{};
    for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
        hidden[h] = l1Biases_[h];
    }

    // 3. Sparse matrix accumulation: hidden[h] += sum(l1Weights[feat, h])
    for (size_t feat : activeFeatures) {
        const size_t offset = feat * HIDDEN_NEURONS;
        for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
            hidden[h] += l1Weights_[offset + h];
        }
    }

    // 4. Apply ReLU activation: max(0.0f, x)
    for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
        if (hidden[h] < 0.0f) {
            hidden[h] = 0.0f;
        }
    }

    // 5. Output neuron: dot product of hidden layer activations with Layer 2 weights + bias
    float output = l2Bias_;
    for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
        output += hidden[h] * l2Weights_[h];
    }

    // 6. Convert to integer centipawns from side-to-move's perspective
    int scoreCp = static_cast<int>(std::round(output));
    return (board.sideToMove() == Colour::WHITE) ? scoreCp : -scoreCp;
}

// =============================================================================
// Weight Loader: Reads raw binary weights.bin file exported from Python
// =============================================================================

bool Network::load(const std::string& path) {
    isLoaded_ = false;

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[NN] Info: Could not open weights file at '" << path
                  << "'. Falling back to classical evaluation.\n";
        return false;
    }

    // 1. Validate magic header ("NNEV")
    uint32_t magic = 0;
    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != MAGIC_HEADER) {
        std::cerr << "[NN] Error: Invalid weights file magic header in '" << path << "'.\n";
        return false;
    }

    // 2. Validate version
    uint32_t version = 0;
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (version != WEIGHTS_VERSION) {
        std::cerr << "[NN] Error: Weights version mismatch (got " << version
                  << ", expected " << WEIGHTS_VERSION << ") in '" << path << "'.\n";
        return false;
    }

    // 3. Read Layer 1 weights (768 x 128 floats = 98,304 floats)
    file.read(reinterpret_cast<char*>(l1Weights_.data()),
              l1Weights_.size() * sizeof(float));

    // 4. Read Layer 1 biases (128 floats)
    file.read(reinterpret_cast<char*>(l1Biases_.data()),
              l1Biases_.size() * sizeof(float));

    // 5. Read Layer 2 weights (128 x 1 floats = 128 floats)
    file.read(reinterpret_cast<char*>(l2Weights_.data()),
              l2Weights_.size() * sizeof(float));

    // 6. Read Layer 2 bias (1 float)
    file.read(reinterpret_cast<char*>(&l2Bias_), sizeof(float));

    // 7. Verify all bytes were read successfully
    if (!file.good()) {
        std::cerr << "[NN] Error: Corrupted or truncated weights file in '" << path << "'.\n";
        return false;
    }

    isLoaded_ = true;
    std::cout << "[NN] Successfully loaded neural network weights from '" << path << "'.\n";
    return true;
}
} // namespace NN
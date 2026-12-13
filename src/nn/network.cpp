#include "../../include/network.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "../../include/search.hpp"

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

    // 6. Extreme weights can still overflow: keep the result castable to int and
    //    distinguishable from a mate score
    constexpr float MAX_EVAL = static_cast<float>(Score::MATE_BOUND - 1);
    if (std::isnan(output)) output = 0.0f;
    output = std::clamp(output, -MAX_EVAL, MAX_EVAL);

    // 7. Convert to integer centipawns from side-to-move's perspective
    int scoreCp = static_cast<int>(std::round(output));
    return (board.sideToMove() == Colour::WHITE) ? scoreCp : -scoreCp;
}

// =============================================================================
// Weight Loader: Parses the weights.bin layout exported from Python
// =============================================================================

LoadResult Network::loadFromMemory(const void* data, size_t size) {
    // Everything is validated before any member is written
    uint32_t header[2]{};  // Magic, version
    if (data == nullptr || size < sizeof(header)) return LoadResult::BAD_SIZE;

    const auto* bytes = static_cast<const unsigned char*>(data);
    std::memcpy(header, bytes, sizeof(header));
    if (header[0] != MAGIC_HEADER) return LoadResult::BAD_MAGIC;
    if (header[1] != WEIGHTS_VERSION) return LoadResult::BAD_VERSION;
    if (size != WEIGHTS_FILE_SIZE) return LoadResult::BAD_SIZE;
    bytes += sizeof(header);

    // memcpy rather than a cast: the buffer may not be aligned for float
    for (size_t offset = 0; offset < size - sizeof(header); offset += sizeof(float)) {
        float value = 0.0f;
        std::memcpy(&value, bytes + offset, sizeof(value));
        if (!std::isfinite(value)) return LoadResult::BAD_VALUE;
    }

    auto read = [&bytes](float* dst, size_t count) {
        std::memcpy(dst, bytes, count * sizeof(float));
        bytes += count * sizeof(float);
    };
    read(l1Weights_.data(), l1Weights_.size());
    read(l1Biases_.data(), l1Biases_.size());
    read(l2Weights_.data(), l2Weights_.size());
    read(&l2Bias_, 1);

    isLoaded_ = true;
    return LoadResult::OK;
}

} // namespace NN

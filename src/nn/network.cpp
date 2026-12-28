#include "../../include/network.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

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
// Accumulator update: hidden[side] = biases + rows of that side's active features
// =============================================================================

namespace {

constexpr int QA = 255;       // Scale of the hidden layer
constexpr int QB = 64;        // Scale of the output weights
constexpr int SCALE = 400;    // Centipawns per unit of network output

// The same piece and square in Black's view: colours swapped, board flipped
constexpr size_t mirrored(size_t feature) {
    return ((feature / 64 + 6) % 12) * 64 + ((feature % 64) ^ 56);
}

// int16 arithmetic wraps (the conversion is modular), so even absurd weights are
// defined and the order of updates cannot matter. __restrict lets these vectorise
void addRow(int16_t* __restrict acc, const int16_t* __restrict add) {
    for (size_t h = 0; h < HIDDEN_NEURONS; ++h) acc[h] = static_cast<int16_t>(acc[h] + add[h]);
}

void subRow(int16_t* __restrict acc, const int16_t* __restrict sub) {
    for (size_t h = 0; h < HIDDEN_NEURONS; ++h) acc[h] = static_cast<int16_t>(acc[h] - sub[h]);
}

void addSubRows(int16_t* __restrict acc, const int16_t* __restrict add,
                const int16_t* __restrict sub) {
    for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
        acc[h] = static_cast<int16_t>(acc[h] + add[h] - sub[h]);
    }
}

}  // namespace

void Network::update(Accumulator& accumulator, const Board& board) const {
    std::array<Bitboard, 12> pieces;
    int changes = 0;
    for (int p = 0; p < 12; ++p) {
        pieces[p] = board.pieces(static_cast<Colour>(p / 6), static_cast<PieceType>(p % 6));
        // Most boards are unchanged, and popcount is not an instruction on every target
        if (accumulator.computed && pieces[p] != accumulator.pieces[p]) {
            changes += std::popcount(pieces[p] ^ accumulator.pieces[p]);
        }
    }

    // Start again from the empty board when that is less work than the differences
    if (!accumulator.computed || (changes > 2 && changes > std::popcount(board.occupied()))) {
        accumulator.values = {l1Biases_, l1Biases_};
        accumulator.pieces.fill(0);
        accumulator.computed = true;
    }

    std::array<size_t, 64> added;  // Features in White's view
    std::array<size_t, 64> removed;
    size_t adds = 0;
    size_t removes = 0;
    for (int p = 0; p < 12; ++p) {
        const Piece piece = static_cast<Piece>(p);
        Bitboard appeared = pieces[p] & ~accumulator.pieces[p];
        Bitboard vanished = accumulator.pieces[p] & ~pieces[p];
        while (appeared) added[adds++] = featureIndex(piece, popLsb(appeared));
        while (vanished) removed[removes++] = featureIndex(piece, popLsb(vanished));
    }
    accumulator.pieces = pieces;

    for (int view = 0; view < 2; ++view) {
        int16_t* acc = accumulator.values[view].data();
        auto row = [&](size_t feature) {
            return l1Weights_.data() + (view ? mirrored(feature) : feature) * HIDDEN_NEURONS;
        };
        // A move usually adds one feature and removes one or two: pair them up
        const size_t pairs = std::min(adds, removes);
        for (size_t i = 0; i < pairs; ++i) addSubRows(acc, row(added[i]), row(removed[i]));
        for (size_t i = pairs; i < adds; ++i) addRow(acc, row(added[i]));
        for (size_t i = pairs; i < removes; ++i) subRow(acc, row(removed[i]));
    }
}

// =============================================================================
// Forward Pass: accumulators -> squared clipped ReLU -> output (centipawns)
// =============================================================================

int Network::evaluate(const Board& board) const {
    Accumulator fresh;
    return evaluate(board, fresh);
}

int Network::evaluate(const Board& board, Accumulator& accumulator) const {
    if (!isLoaded_) return 0;
    update(accumulator, board);

    const int us = board.sideToMove() == Colour::WHITE ? 0 : 1;
    int64_t sum = 0;
    for (int half = 0; half < 2; ++half) {  // Side to move first
        const int16_t* acc = accumulator.values[us ^ half].data();
        const int16_t* weights = l2Weights_.data() + half * HIDDEN_NEURONS;
        // Ternaries on int16, not std::clamp: only this form becomes multiply-add (pmaddwd)
        auto clipped = [acc](size_t h) {
            int16_t v = acc[h];
            v = v < 0 ? int16_t{0} : v;
            return v > QA ? static_cast<int16_t>(QA) : v;
        };

        if (narrow_) {
            // (v * w) * v as int16 pairs. 256 terms of at most 32385 * 255 fit in int32
            int32_t part = 0;
            for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
                const int16_t v = clipped(h);
                const int16_t weighted = static_cast<int16_t>(v * weights[h]);
                part += weighted * v;
            }
            sum += part;
        } else {
            for (size_t h = 0; h < HIDDEN_NEURONS; ++h) {
                const int32_t v = clipped(h);
                sum += v * v * weights[h];  // At most 255^2 * 32767: fits in int32
            }
        }
    }

    // Divisions truncate toward zero, as in the trainer's quantised evaluation.
    // Extreme weights must stay distinguishable from a mate score
    constexpr int64_t MAX_EVAL = Score::MATE_BOUND - 1;
    const int64_t score = (sum / QA + l2Bias_) * SCALE / (QA * QB);
    return static_cast<int>(std::clamp(score, -MAX_EVAL, MAX_EVAL));
}

// =============================================================================
// Weight Loader: Parses the weights.bin layout exported from Python
// =============================================================================

namespace {

// round(value / divisor * scale), in the order the trainer computes it, half away from
// zero, saturated to +-max of T (symmetric, so that opposite weights stay opposite).
// memcpy rather than a cast: the buffer may not be aligned for float
template <typename T>
void quantise(const unsigned char*& bytes, T* dst, size_t count, int scale, int divisor = 1) {
    constexpr double LIMIT = std::numeric_limits<T>::max();
    for (size_t i = 0; i < count; ++i, bytes += sizeof(float)) {
        float value = 0.0f;
        std::memcpy(&value, bytes, sizeof(value));
        const double scaled = static_cast<double>(value) / divisor * scale;
        dst[i] = static_cast<T>(std::lround(std::clamp(scaled, -LIMIT, LIMIT)));
    }
}

}  // namespace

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

    quantise(bytes, l1Weights_.data(), l1Weights_.size(), QA);
    quantise(bytes, l1Biases_.data(), l1Biases_.size(), QA);
    quantise(bytes, l2Weights_.data(), l2Weights_.size(), QB, SCALE);
    quantise(bytes, &l2Bias_, 1, QA * QB, SCALE);
    narrow_ = std::all_of(l2Weights_.begin(), l2Weights_.end(),
                          [](int16_t w) { return w >= -127 && w <= 127; });

    isLoaded_ = true;
    return LoadResult::OK;
}

} // namespace NN

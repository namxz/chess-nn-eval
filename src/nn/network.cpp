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

// int16 arithmetic wraps (the conversion is modular), so even absurd weights are
// defined and the order of updates cannot matter. __restrict lets these vectorise
template <size_t H>
void addRow(int16_t* __restrict acc, const int16_t* __restrict add) {
    for (size_t h = 0; h < H; ++h) acc[h] = static_cast<int16_t>(acc[h] + add[h]);
}

template <size_t H>
void subRow(int16_t* __restrict acc, const int16_t* __restrict sub) {
    for (size_t h = 0; h < H; ++h) acc[h] = static_cast<int16_t>(acc[h] - sub[h]);
}

template <size_t H>
void addSubRows(int16_t* __restrict acc, const int16_t* __restrict add,
                const int16_t* __restrict sub) {
    for (size_t h = 0; h < H; ++h) {
        acc[h] = static_cast<int16_t>(acc[h] + add[h] - sub[h]);
    }
}

// Σ v * v * w over one side's half, v = the accumulator clipped to [0, QA]
template <size_t H>
int64_t halfSum(const int16_t* acc, const int16_t* weights, bool narrow) {
    // Ternaries on int16, not std::clamp: only this form becomes multiply-add (pmaddwd)
    auto clipped = [acc](size_t h) {
        int16_t v = acc[h];
        v = v < 0 ? int16_t{0} : v;
        return v > QA ? static_cast<int16_t>(QA) : v;
    };

    int64_t sum = 0;
    if (narrow) {
        // (v * w) * v as int16 pairs. 256 terms of at most 32385 * 255 fit in int32
        constexpr size_t BLOCK = 256;
        for (size_t first = 0; first < H; first += BLOCK) {
            int32_t part = 0;
            for (size_t h = first; h < first + BLOCK; ++h) {
                const int16_t v = clipped(h);
                const int16_t weighted = static_cast<int16_t>(v * weights[h]);
                part += weighted * v;
            }
            sum += part;
        }
    } else {
        for (size_t h = 0; h < H; ++h) {
            const int32_t v = clipped(h);
            sum += v * v * weights[h];  // At most 255^2 * 32767: fits in int32
        }
    }
    return sum;
}

}  // namespace

// The hidden layer of one view (0 White's, 1 Black's), brought up to date
template <size_t H>
const int16_t* Network::update(Accumulator& accumulator, const std::array<Bitboard, 12>& pieces,
                               Bitboard occupied, int view) const {
    // Which features this view uses follows from its own king. A board without one
    // (only the empty board of the tests) is neither mirrored nor in a zone but 0
    size_t flip = 0;
    size_t zone = 0;
    const Bitboard king = pieces[view * 6 + static_cast<int>(PieceType::KING)];
    if (mirror_ && king) {
        const unsigned square = static_cast<unsigned>(std::countr_zero(king)) ^ (view ? 56u : 0u);
        flip = (square & 7) < 4 ? 7 : 0;
        zone = zoneTable_[(square >> 3) * 4 + ((square & 7) ^ flip) - 4];
    }
    AccumulatorEntry& entry =
        accumulator.entries[(view * 2 + (flip != 0)) * zones_ + zone];

    std::array<const int16_t*, 64> added;  // Weight rows
    std::array<const int16_t*, 64> removed;
    size_t adds = 0;
    size_t removes = 0;
    const size_t squareFlip = (view ? 56 : 0) ^ flip;
    // Lists the rows of the pieces that differ from the entry's
    auto compare = [&]() {
        adds = 0;
        removes = 0;
        for (int p = 0; p < 12; ++p) {
            if (pieces[p] == entry.pieces[p]) continue;  // Most boards are unchanged
            // Black's view swaps the colours
            const size_t piece = static_cast<size_t>(view ? (p + 6) % 12 : p);
            const int16_t* rows = l1Weights_.data() + (zone * INPUT_FEATURES + piece * 64) * H;
            Bitboard appeared = pieces[p] & ~entry.pieces[p];
            Bitboard vanished = entry.pieces[p] & ~pieces[p];
            while (appeared) {
                added[adds++] = rows + (static_cast<size_t>(popLsb(appeared)) ^ squareFlip) * H;
            }
            while (vanished) {
                removed[removes++] =
                    rows + (static_cast<size_t>(popLsb(vanished)) ^ squareFlip) * H;
            }
        }
    };
    if (entry.computed) compare();

    // Start again from the empty board when that is less work than the differences.
    // (popcount is not an instruction on every target, so ask only when it can matter)
    int16_t* acc = entry.values.data();
    if (!entry.computed ||
        (adds + removes > 2 && adds + removes > static_cast<size_t>(std::popcount(occupied)))) {
        std::copy_n(l1Biases_.data(), H, acc);
        entry.pieces.fill(0);
        entry.computed = true;
        compare();
    }
    entry.pieces = pieces;

    // A move usually adds one feature and removes one or two: pair them up
    const size_t pairs = std::min(adds, removes);
    for (size_t i = 0; i < pairs; ++i) addSubRows<H>(acc, added[i], removed[i]);
    for (size_t i = pairs; i < adds; ++i) addRow<H>(acc, added[i]);
    for (size_t i = pairs; i < removes; ++i) subRow<H>(acc, removed[i]);
    return acc;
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

    const size_t entries = 4 * zones_;  // Views x mirrorings x zones
    if (!accumulator.computed || accumulator.entries.size() != entries) {
        accumulator.entries.resize(entries);
        for (AccumulatorEntry& entry : accumulator.entries) entry.computed = false;
        accumulator.computed = true;
    }
    return hidden_ == MAX_HIDDEN ? forward<MAX_HIDDEN>(board, accumulator)
                                 : forward<HIDDEN_NEURONS>(board, accumulator);
}

template <size_t H>
int Network::forward(const Board& board, Accumulator& accumulator) const {
    std::array<Bitboard, 12> pieces;
    for (int p = 0; p < 12; ++p) {
        pieces[p] = board.pieces(static_cast<Colour>(p / 6), static_cast<PieceType>(p % 6));
    }

    size_t bucket = 0;
    if (buckets_ > 1) {
        const int count = std::popcount(board.occupied());
        bucket = std::min(buckets_ - 1, static_cast<size_t>(std::max(count - 2, 0) / 4));
    }
    const int16_t* weights = l2Weights_.data() + bucket * 2 * H;

    const int us = board.sideToMove() == Colour::WHITE ? 0 : 1;
    int64_t sum = 0;
    for (int half = 0; half < 2; ++half) {  // Side to move first
        const int16_t* acc = update<H>(accumulator, pieces, board.occupied(), us ^ half);
        sum += halfSum<H>(acc, weights + half * H, narrow_);
    }

    // Divisions truncate toward zero, as in the trainer's quantised evaluation.
    // Extreme weights must stay distinguishable from a mate score
    constexpr int64_t MAX_EVAL = Score::MATE_BOUND - 1;
    const int64_t score = (sum / QA + l2Biases_[bucket]) * SCALE / (QA * QB);
    return static_cast<int>(std::clamp(score, -MAX_EVAL, MAX_EVAL));
}

// =============================================================================
// Weight Loader: Parses the weights.bin layouts exported from Python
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

// Copies 'count' little-endian integers, as stored in version 3
template <typename T>
void read(const unsigned char*& bytes, std::vector<T>& dst, size_t count) {
    dst.resize(count);
    std::memcpy(dst.data(), bytes, count * sizeof(T));
    bytes += count * sizeof(T);
}

}  // namespace

void Network::finishLoading() {
    narrow_ = std::all_of(l2Weights_.begin(), l2Weights_.end(),
                          [](int16_t w) { return w >= -127 && w <= 127; });
    isLoaded_ = true;
}

LoadResult Network::loadBucketed(const unsigned char* bytes, size_t size) {
    constexpr size_t HEADER = 5 * sizeof(uint32_t) + ZONE_TABLE_SIZE;
    if (size < HEADER) return LoadResult::BAD_SIZE;

    uint32_t fields[3]{};  // H, K, O, after magic and version
    std::memcpy(fields, bytes + 2 * sizeof(uint32_t), sizeof(fields));
    const size_t hidden = fields[0];
    const size_t zones = fields[1];
    const size_t buckets = fields[2];
    if ((hidden != HIDDEN_NEURONS && hidden != MAX_HIDDEN) || zones < 1 || zones > MAX_ZONES ||
        buckets < 1 || buckets > MAX_BUCKETS) {
        return LoadResult::BAD_VALUE;
    }

    const unsigned char* table = bytes + 5 * sizeof(uint32_t);
    if (std::any_of(table, table + ZONE_TABLE_SIZE,
                    [zones](unsigned char zone) { return zone >= zones; })) {
        return LoadResult::BAD_VALUE;
    }

    const size_t l1 = zones * INPUT_FEATURES * hidden;
    const size_t l2 = buckets * 2 * hidden;
    if (size != HEADER + (l1 + hidden + l2) * sizeof(int16_t) + buckets * sizeof(int32_t)) {
        return LoadResult::BAD_SIZE;
    }

    mirror_ = true;
    hidden_ = hidden;
    zones_ = zones;
    buckets_ = buckets;
    std::copy_n(table, ZONE_TABLE_SIZE, zoneTable_.begin());
    bytes += HEADER;
    read(bytes, l1Weights_, l1);
    read(bytes, l1Biases_, hidden);
    read(bytes, l2Weights_, l2);
    read(bytes, l2Biases_, buckets);
    finishLoading();
    return LoadResult::OK;
}

LoadResult Network::loadFromMemory(const void* data, size_t size) {
    // Everything is validated before any member is written
    uint32_t header[2]{};  // Magic, version
    if (data == nullptr || size < sizeof(header)) return LoadResult::BAD_SIZE;

    const auto* bytes = static_cast<const unsigned char*>(data);
    std::memcpy(header, bytes, sizeof(header));
    if (header[0] != MAGIC_HEADER) return LoadResult::BAD_MAGIC;
    if (header[1] == BUCKETED_VERSION) return loadBucketed(bytes, size);
    if (header[1] != WEIGHTS_VERSION) return LoadResult::BAD_VERSION;
    if (size != WEIGHTS_FILE_SIZE) return LoadResult::BAD_SIZE;
    bytes += sizeof(header);

    // memcpy rather than a cast: the buffer may not be aligned for float
    for (size_t offset = 0; offset < size - sizeof(header); offset += sizeof(float)) {
        float value = 0.0f;
        std::memcpy(&value, bytes + offset, sizeof(value));
        if (!std::isfinite(value)) return LoadResult::BAD_VALUE;
    }

    mirror_ = false;
    hidden_ = HIDDEN_NEURONS;
    zones_ = 1;
    buckets_ = 1;
    l1Weights_.resize(INPUT_FEATURES * HIDDEN_NEURONS);
    l1Biases_.resize(HIDDEN_NEURONS);
    l2Weights_.resize(L2_INPUTS);
    l2Biases_.resize(1);
    quantise(bytes, l1Weights_.data(), l1Weights_.size(), QA);
    quantise(bytes, l1Biases_.data(), l1Biases_.size(), QA);
    quantise(bytes, l2Weights_.data(), l2Weights_.size(), QB, SCALE);
    quantise(bytes, l2Biases_.data(), 1, QA * QB, SCALE);
    finishLoading();
    return LoadResult::OK;
}

} // namespace NN

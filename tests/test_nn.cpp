#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "board.hpp"
#include "engine_session.hpp"
#include "movegen.hpp"
#include "network.hpp"
#include "types.hpp"

// -----------------------------------------------------------------------------
// Test 1: Feature Extraction on Starting Position
// -----------------------------------------------------------------------------
TEST(NetworkTest, FeatureExtractionStartingPosition) {
    Board board;
    board.setStartingPosition();

    NN::Network nn;
    std::vector<size_t> activeFeatures;
    nn.extractFeatures(board, activeFeatures);

    // Exactly 32 pieces exist in the starting chess position
    EXPECT_EQ(activeFeatures.size(), 32);

    // Verify specific key pieces are active at their starting squares
    size_t e2WhitePawn = NN::featureIndex(Piece::W_PAWN, Square::SQ_E2);
    size_t e1WhiteKing = NN::featureIndex(Piece::W_KING, Square::SQ_E1);
    size_t e8BlackKing = NN::featureIndex(Piece::B_KING, Square::SQ_E8);
    size_t d8BlackQueen = NN::featureIndex(Piece::B_QUEEN, Square::SQ_D8);

    auto hasFeature = [&](size_t idx) {
        return std::find(activeFeatures.begin(), activeFeatures.end(), idx) != activeFeatures.end();
    };

    EXPECT_TRUE(hasFeature(e2WhitePawn));
    EXPECT_TRUE(hasFeature(e1WhiteKing));
    EXPECT_TRUE(hasFeature(e8BlackKing));
    EXPECT_TRUE(hasFeature(d8BlackQueen));

    // An empty square (e.g. e4) must not have any active features
    size_t e4WhitePawn = NN::featureIndex(Piece::W_PAWN, Square::SQ_E4);
    EXPECT_FALSE(hasFeature(e4WhitePawn));
}

// -----------------------------------------------------------------------------
// Test 2: Unloaded Network Fallback Behaviour
// -----------------------------------------------------------------------------
TEST(NetworkTest, UnloadedFallback) {
    NN::Network nn;

    EXPECT_FALSE(nn.isLoaded());

    Board board;
    board.setStartingPosition();
    EXPECT_EQ(nn.evaluate(board), 0);

    // Loading a non-existent file must fail gracefully without crashing
    EXPECT_FALSE(nn.load("non_existent_file_xyz.bin"));
    EXPECT_FALSE(nn.isLoaded());
}

// -----------------------------------------------------------------------------
// Test 3: Synthetic Weights File Creation, Loading & Forward Pass
// -----------------------------------------------------------------------------
TEST(NetworkTest, SyntheticWeightsForwardPass) {
    const std::string testFile = "test_synthetic_weights.bin";

    // 1. Generate a valid binary weights file with known values
    {
        std::ofstream out(testFile, std::ios::binary);
        ASSERT_TRUE(out.is_open());

        uint32_t magic = NN::MAGIC_HEADER;
        uint32_t version = NN::WEIGHTS_VERSION;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));

        // Layer 1 weights: 768 x 256 floats that quantise to 5
        std::vector<float> l1W(NN::INPUT_FEATURES * NN::HIDDEN_NEURONS, 5.0f / 255);
        out.write(reinterpret_cast<const char*>(l1W.data()), l1W.size() * sizeof(float));

        // Layer 1 biases: 256 floats filled with 0.0f
        std::vector<float> l1B(NN::HIDDEN_NEURONS, 0.0f);
        out.write(reinterpret_cast<const char*>(l1B.data()), l1B.size() * sizeof(float));

        // Layer 2 weights: 512 floats in centipawns that quantise to 1
        std::vector<float> l2W(NN::L2_INPUTS, 6.25f);
        out.write(reinterpret_cast<const char*>(l2W.data()), l2W.size() * sizeof(float));

        // Layer 2 bias: 1 float = 15.0f
        float l2B = 15.0f;
        out.write(reinterpret_cast<const char*>(&l2B), sizeof(float));
    }

    // 2. Load into network
    NN::Network nn;
    EXPECT_TRUE(nn.load(testFile));
    EXPECT_TRUE(nn.isLoaded());

    // 3. Verify forward pass on starting position
    // Math:
    // 32 active pieces -> v = 32 * 5 = 160 in all 512 neurons
    // sum = 512 * 160^2 * 1 / 255 = 51400; bias = 15 * 16320 / 400 = 612
    // score = (51400 + 612) * 400 / 16320 = 1274
    Board board;
    board.setStartingPosition();
    int score = nn.evaluate(board);
    EXPECT_EQ(score, 1274);

    // Clean up temporary test file
    std::filesystem::remove(testFile);
}

// -----------------------------------------------------------------------------
// Test 4: Header Validation Rejection
// -----------------------------------------------------------------------------
TEST(NetworkTest, RejectsInvalidMagicHeader) {
    const std::string badFile = "test_bad_magic.bin";

    {
        std::ofstream out(badFile, std::ios::binary);
        uint32_t badMagic = 0xDEADBEEF;
        uint32_t version = NN::WEIGHTS_VERSION;
        out.write(reinterpret_cast<const char*>(&badMagic), sizeof(badMagic));
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    }

    NN::Network nn;
    EXPECT_FALSE(nn.load(badFile));
    EXPECT_FALSE(nn.isLoaded());

    std::filesystem::remove(badFile);
}

// -----------------------------------------------------------------------------
// Two-perspective integer network, checked against a plain reference
// -----------------------------------------------------------------------------

namespace {

constexpr size_t kL1Biases = NN::INPUT_FEATURES * NN::HIDDEN_NEURONS;
constexpr size_t kL2Weights = kL1Biases + NN::HIDDEN_NEURONS;
constexpr size_t kL2Bias = kL2Weights + NN::L2_INPUTS;
constexpr size_t kParameters = kL2Bias + 1;

std::vector<unsigned char> toFile(const std::vector<float>& weights,
                                  uint32_t version = NN::WEIGHTS_VERSION) {
    const uint32_t header[2] = {NN::MAGIC_HEADER, version};
    std::vector<unsigned char> bytes(sizeof(header) + weights.size() * sizeof(float));
    std::memcpy(bytes.data(), header, sizeof(header));
    std::memcpy(bytes.data() + sizeof(header), weights.data(), weights.size() * sizeof(float));
    return bytes;
}

// Uniform in [-l1, l1] for layer 1 and [-l2, l2] centipawns for the output weights
std::vector<float> randomWeights(float l1, float l2, unsigned seed) {
    std::mt19937 rng(seed);
    auto uniform = [&rng](float limit) {
        return limit * (static_cast<float>(rng() % 20001) / 10000.0f - 1.0f);
    };
    std::vector<float> weights(kParameters);
    for (size_t i = 0; i < kL2Weights; ++i) weights[i] = uniform(l1);
    for (size_t i = kL2Weights; i < kL2Bias; ++i) weights[i] = uniform(l2);
    weights[kL2Bias] = 23.0f;
    return weights;
}

long long saturated(double value, long long limit) {
    if (value >= static_cast<double>(limit)) return limit;
    if (value <= -static_cast<double>(limit)) return -limit;
    return std::llround(value);
}

// The specified arithmetic, written as slowly and plainly as possible
int reference(const std::vector<float>& file, const Board& board) {
    const bool black = board.sideToMove() == Colour::BLACK;
    long long sum = 0;
    for (int half = 0; half < 2; ++half) {
        const bool blackView = black != (half == 1);
        for (size_t h = 0; h < NN::HIDDEN_NEURONS; ++h) {
            long long acc = saturated(static_cast<double>(file[kL1Biases + h]) * 255, 32767);
            for (int sq = 0; sq < 64; ++sq) {
                const Piece piece = board.pieceAt(static_cast<Square>(sq));
                if (piece == Piece::NONE) continue;
                int p = static_cast<int>(piece);
                int s = sq;
                if (blackView) {
                    p = (p + 6) % 12;
                    s ^= 56;
                }
                const float w = file[(p * 64 + s) * NN::HIDDEN_NEURONS + h];
                acc += saturated(static_cast<double>(w) * 255, 32767);
            }
            const long long v = std::clamp<long long>(static_cast<int16_t>(acc), 0, 255);
            const float w2 = file[kL2Weights + half * NN::HIDDEN_NEURONS + h];
            sum += v * v * saturated(static_cast<double>(w2) / 400 * 64, 32767);
        }
    }
    const long long b2 =
        saturated(static_cast<double>(file[kL2Bias]) / 400 * 16320, 2147483647);
    const long long score = (sum / 255 + b2) * 400 / 16320;
    const long long limit = Score::MATE_BOUND - 1;
    return static_cast<int>(std::clamp(score, -limit, limit));
}

// Positions of random games: every move, with a null move now and then
struct Kinds {
    int castles{0}, enPassants{0}, promotions{0}, nulls{0};
};

template <typename Visit>
Kinds playRandomGames(int games, Visit visit) {
    initAttackTables();
    const char* starts[] = {
        STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/1P4P1/8/2pP4/4Pp2/8/1p4p1/R3K2R w KQkq c6 0 1"};
    std::mt19937 rng(7);
    Kinds kinds;
    for (int game = 0; game < games; ++game) {
        Board board;
        EXPECT_TRUE(board.setFen(starts[game % 3]));
        for (int ply = 0; ply < 120; ++ply) {
            visit(board);
            MoveList moves;
            generateLegalMoves(board, moves);
            if (moves.empty()) break;
            if (rng() % 10 == 0 && !isInCheck(board, board.sideToMove())) {
                board.flipSideToMove();
                ++kinds.nulls;
                continue;
            }
            const Move m = moves[rng() % moves.size()];
            kinds.castles += m.flag() == MoveFlag::KING_CASTLE || m.flag() == MoveFlag::QUEEN_CASTLE;
            kinds.enPassants += m.flag() == MoveFlag::EN_PASSANT;
            kinds.promotions += m.isPromotion();
            board.makeMove(m);
        }
    }
    return kinds;
}

// Colours swapped, board flipped, side to move changed
std::string mirrorFen(const std::string& fen) {
    std::istringstream in(fen);
    std::string placement, side, castling, ep, halfmove, fullmove;
    in >> placement >> side >> castling >> ep >> halfmove >> fullmove;

    auto swapCase = [](std::string text) {
        for (char& c : text) {
            const auto u = static_cast<unsigned char>(c);
            c = static_cast<char>(std::isupper(u) ? std::tolower(u) : std::toupper(u));
        }
        return text;
    };
    std::istringstream ranks(placement);
    std::string rank, flipped;
    while (std::getline(ranks, rank, '/')) {
        flipped = swapCase(rank) + (flipped.empty() ? "" : "/") + flipped;
    }
    if (castling != "-") castling = swapCase(castling);
    if (ep != "-") ep[1] = ep[1] == '3' ? '6' : '3';
    return flipped + (side == "w" ? " b " : " w ") + castling + " " + ep + " " + halfmove + " " +
           fullmove;
}

struct WeightSet {
    const char* name;
    float l1, l2;
};

// Trained-like (int16 pair path), large output weights (wide path), and weights whose
// accumulators wrap or whose integers saturate
constexpr WeightSet kWeightSets[] = {
    {"trained", 0.4f, 100.0f}, {"wide", 0.4f, 3000.0f}, {"extreme", 90.0f, 400000.0f}};

}  // namespace

TEST(NetworkTest, MatchesPlainReference) {
    for (const WeightSet& set : kWeightSets) {
        const auto weights = randomWeights(set.l1, set.l2, 1);
        const auto bytes = toFile(weights);
        NN::Network nn;
        ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

        int positions = 0, unclamped = 0;
        playRandomGames(6, [&](const Board& board) {
            if (positions++ % 5 != 0) return;
            const int expected = reference(weights, board);
            unclamped += std::abs(expected) < Score::MATE_BOUND - 1;
            ASSERT_EQ(nn.evaluate(board), expected) << set.name << " " << board.toFen();
        });
        EXPECT_GT(unclamped, 0) << set.name;
    }
}

TEST(NetworkTest, MirroredPositionsScoreTheSame) {
    const auto bytes = toFile(randomWeights(0.4f, 100.0f, 2));
    NN::Network nn;
    ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

    int sideMatters = 0;
    playRandomGames(6, [&](const Board& board) {
        Board mirror;
        ASSERT_TRUE(mirror.setFen(mirrorFen(board.toFen()))) << board.toFen();
        ASSERT_EQ(nn.evaluate(mirror), nn.evaluate(board)) << board.toFen();

        Board passed = board;
        passed.flipSideToMove();
        sideMatters += nn.evaluate(passed) != nn.evaluate(board);
    });
    EXPECT_GT(sideMatters, 100);  // Not satisfied by ignoring the perspective
}

TEST(NetworkTest, IncrementalMatchesFromScratch) {
    for (const WeightSet& set : kWeightSets) {
        const auto bytes = toFile(randomWeights(set.l1, set.l2, 3));
        NN::Network nn;
        ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

        // One accumulator throughout: it also has to cross from game to game and
        // skip positions that were never evaluated
        NN::Accumulator accumulator;
        int positions = 0;
        const Kinds kinds = playRandomGames(30, [&](const Board& board) {
            if (++positions % 7 < 2) return;
            ASSERT_EQ(nn.evaluate(board, accumulator), nn.evaluate(board))
                << set.name << " " << board.toFen();
        });
        EXPECT_GT(kinds.castles, 0);
        EXPECT_GT(kinds.enPassants, 0);
        EXPECT_GT(kinds.promotions, 0);
        EXPECT_GT(kinds.nulls, 0);
    }
}

TEST(NetworkTest, SearchForgetsAccumulatorsOfPreviousWeights) {
    const auto first = toFile(randomWeights(0.4f, 100.0f, 4));
    const auto second = toFile(randomWeights(0.4f, 100.0f, 5));

    EngineSession session{1};
    ASSERT_TRUE(session.loadWeights(first.data(), first.size()));
    session.search(3);
    ASSERT_TRUE(session.loadWeights(second.data(), second.size()));
    session.newGame();  // Clears the cache and move ordering, leaving the accumulator
    const SearchInfo again = session.search(3);

    EngineSession fresh{1};
    ASSERT_TRUE(fresh.loadWeights(second.data(), second.size()));
    const SearchInfo expected = fresh.search(3);
    EXPECT_EQ(again.score, expected.score);
    EXPECT_EQ(again.nodes, expected.nodes);
    EXPECT_EQ(again.bestMove, expected.bestMove);

    // The static evaluation on its own, with no search in between to reset it
    session.evaluate();
    ASSERT_TRUE(session.loadWeights(first.data(), first.size()));
    NN::Network plain;
    ASSERT_EQ(plain.loadFromMemory(first.data(), first.size()), NN::LoadResult::OK);
    EXPECT_EQ(session.evaluate(), plain.evaluate(session.board()));
}

TEST(NetworkTest, OutputSumDoesNotOverflow) {
    // Every neuron at 255: 512 * 255^2 * w2 is beyond int32 from |w2| = 63
    for (int w2 : {127, -127, 128, -128, 129, 32767}) {
        std::vector<float> weights(kParameters, 0.0f);
        for (size_t h = 0; h < NN::HIDDEN_NEURONS; ++h) weights[kL1Biases + h] = 1.0f;
        for (size_t i = kL2Weights; i < kL2Bias; ++i) {
            weights[i] = 6.25f * static_cast<float>(w2);
        }
        const auto bytes = toFile(weights);
        NN::Network nn;
        ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

        Board board;
        EXPECT_EQ(nn.evaluate(board), w2 > 0 ? Score::MATE_BOUND - 1 : -(Score::MATE_BOUND - 1))
            << w2;
    }
}

TEST(NetworkTest, SaturatesExtremeWeights) {
    Board board;
    auto evaluateWith = [&](const std::vector<std::pair<size_t, float>>& entries) {
        std::vector<float> weights(kParameters, 0.0f);
        for (auto [index, value] : entries) weights[index] = value;
        const auto bytes = toFile(weights);
        NN::Network nn;
        EXPECT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);
        return nn.evaluate(board);
    };

    // v = 255, w2 = 10: 255 * 10 * 400 / 16320 = 62. A wrapped 200 * 255 would give v = 0
    constexpr size_t kingE1 = NN::featureIndex(Piece::W_KING, Square::SQ_E1);
    EXPECT_EQ(evaluateWith({{kL1Biases, 200.0f}, {kL2Weights, 62.5f}}), 62);
    EXPECT_EQ(evaluateWith({{kingE1 * NN::HIDDEN_NEURONS, 200.0f}, {kL2Weights, 62.5f}}), 62);
    // w2 = +-32767, symmetric: 255 * 32767 * 400 / 16320 = 204793, then clamped
    EXPECT_EQ(evaluateWith({{kL1Biases, 1.0f}, {kL2Weights, 1e9f}}), Score::MATE_BOUND - 1);
    EXPECT_EQ(evaluateWith({{kL1Biases, 1.0f}, {kL2Weights, -1e9f}}), -(Score::MATE_BOUND - 1));
    // 1 / 255 as v: 32767 / 255 = 128, * 400 / 16320 = 3
    EXPECT_EQ(evaluateWith({{kL1Biases, 1.0f / 255}, {kL2Weights, 1e9f}}), 3);
    EXPECT_EQ(evaluateWith({{kL1Biases, 1.0f / 255}, {kL2Weights, -1e9f}}), -3);
}

TEST(NetworkTest, BiasOnlyFileScoresTheBias) {
    Board board;
    auto evaluateBias = [&](int bias) {
        std::vector<float> weights(kParameters, 0.0f);
        weights[kL2Bias] = static_cast<float>(bias);
        const auto bytes = toFile(weights);
        NN::Network nn;
        EXPECT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);
        return nn.evaluate(board);
    };

    for (int bias : {0, 1, 2, 5, 7, -5, -7, 42, -42, 1000, -1000, 89'997}) {
        EXPECT_EQ(evaluateBias(bias), bias);
    }
    // The bias is held in units of 400 / 16320 centipawns (b * 40.8) and the result
    // truncates, so where that rounds down the score is one short, toward zero
    for (int bias = -20; bias <= 20; ++bias) {
        const int rest = std::abs(bias) % 5;
        const int lost = rest >= 3 ? (bias > 0 ? 1 : -1) : 0;
        EXPECT_EQ(evaluateBias(bias), bias - lost) << bias;
    }
}

TEST(NetworkTest, RejectsOldVersionAndWrongSizes) {
    const std::vector<float> weights(kParameters, 0.0f);
    const std::vector<float> version1(768 * 128 + 128 + 128 + 1, 0.0f);
    NN::Network nn;

    auto load = [&nn](const std::vector<unsigned char>& bytes) {
        return nn.loadFromMemory(bytes.data(), bytes.size());
    };
    EXPECT_EQ(load(toFile(version1, 1)), NN::LoadResult::BAD_VERSION);
    EXPECT_EQ(load(toFile(weights, 1)), NN::LoadResult::BAD_VERSION);
    EXPECT_EQ(load(toFile(version1)), NN::LoadResult::BAD_SIZE);
    for (int delta : {-4, -1, 1, 4}) {
        auto bytes = toFile(weights);
        bytes.resize(bytes.size() + delta);
        EXPECT_EQ(load(bytes), NN::LoadResult::BAD_SIZE) << delta;
    }
    EXPECT_FALSE(nn.isLoaded());
    EXPECT_EQ(load(toFile(weights)), NN::LoadResult::OK);
}

// -----------------------------------------------------------------------------
// Version 3: king zones, mirroring by the own king and output buckets
// -----------------------------------------------------------------------------

namespace {

struct Bucketed {
    uint32_t hidden, zones, buckets;
    std::array<uint8_t, NN::ZONE_TABLE_SIZE> table{};
    std::vector<int16_t> l1, l1Biases, l2;
    std::vector<int32_t> l2Biases;

    std::vector<unsigned char> file() const {
        std::vector<unsigned char> bytes;
        auto add = [&bytes](const void* data, size_t size) {
            const auto* from = static_cast<const unsigned char*>(data);
            bytes.insert(bytes.end(), from, from + size);
        };
        const uint32_t header[5] = {NN::MAGIC_HEADER, NN::BUCKETED_VERSION, hidden, zones,
                                    buckets};
        add(header, sizeof(header));
        add(table.data(), table.size());
        add(l1.data(), l1.size() * sizeof(int16_t));
        add(l1Biases.data(), l1Biases.size() * sizeof(int16_t));
        add(l2.data(), l2.size() * sizeof(int16_t));
        add(l2Biases.data(), l2Biases.size() * sizeof(int32_t));
        return bytes;
    }
};

// Layer 1 uniform in [-l1, l1], output weights in [-l2, l2]
Bucketed randomBucketed(uint32_t hidden, uint32_t zones, uint32_t buckets, int l1, int l2) {
    std::mt19937 rng(hidden + zones + buckets + static_cast<unsigned>(l2));
    auto uniform = [&rng](int limit) {
        return static_cast<int>(rng() % (2 * limit + 1)) - limit;
    };
    Bucketed net{hidden, zones, buckets, {}, {}, {}, {}, {}};
    for (size_t i = 0; i < net.table.size(); ++i) {
        net.table[i] = static_cast<uint8_t>((i + i / 4) % zones);
    }
    net.l1.resize(zones * 768 * hidden);
    net.l1Biases.resize(hidden);
    net.l2.resize(buckets * 2 * hidden);
    net.l2Biases.resize(buckets);
    for (auto& w : net.l1) w = static_cast<int16_t>(uniform(l1));
    for (auto& w : net.l1Biases) w = static_cast<int16_t>(uniform(l1) + 40);
    for (auto& w : net.l2) w = static_cast<int16_t>(uniform(l2));
    for (auto& b : net.l2Biases) b = uniform(100000);
    return net;
}

int referenceBucketed(const Bucketed& net, const Board& board) {
    const bool black = board.sideToMove() == Colour::BLACK;
    const int count = std::popcount(board.occupied());
    const int bucket =
        std::min(static_cast<int>(net.buckets) - 1, std::max(count - 2, 0) / 4);
    long long sum = 0;
    for (int half = 0; half < 2; ++half) {
        const bool blackView = black != (half == 1);
        std::vector<std::pair<int, int>> pieces;  // Piece and square in this view
        int king = -1;
        for (int sq = 0; sq < 64; ++sq) {
            const Piece piece = board.pieceAt(static_cast<Square>(sq));
            if (piece == Piece::NONE) continue;
            int p = static_cast<int>(piece);
            int s = sq;
            if (blackView) {
                p = (p + 6) % 12;
                s ^= 56;
            }
            if (p == 5) king = s;
            pieces.emplace_back(p, s);
        }
        const int flip = king >= 0 && king % 8 < 4 ? 7 : 0;
        const int zone = king >= 0 ? net.table[(king / 8) * 4 + ((king ^ flip) % 8) - 4] : 0;
        for (uint32_t h = 0; h < net.hidden; ++h) {
            long long acc = net.l1Biases[h];
            for (auto [p, s] : pieces) {
                acc += net.l1[((zone * 768) + p * 64 + (s ^ flip)) * net.hidden + h];
            }
            const long long v = std::clamp<long long>(static_cast<int16_t>(acc), 0, 255);
            sum += v * v * net.l2[(bucket * 2 + half) * net.hidden + h];
        }
    }
    const long long score = (sum / 255 + net.l2Biases[bucket]) * 400 / 16320;
    const long long limit = Score::MATE_BOUND - 1;
    return static_cast<int>(std::clamp(score, -limit, limit));
}

// Both widths, one zone and several, and output weights on the wide path too
std::vector<Bucketed> bucketedSets() {
    return {randomBucketed(256, 4, 8, 100, 127), randomBucketed(512, 4, 8, 100, 127),
            randomBucketed(512, 16, 3, 3000, 32767), randomBucketed(256, 1, 1, 100, 100)};
}

// Files a to h swapped, without castling rights
std::string fileMirrorFen(const std::string& fen) {
    std::istringstream in(fen);
    std::string placement, side, castling, ep, halfmove, fullmove;
    in >> placement >> side >> castling >> ep >> halfmove >> fullmove;

    std::istringstream ranks(placement);
    std::string rank, mirrored;
    while (std::getline(ranks, rank, '/')) {
        std::reverse(rank.begin(), rank.end());
        mirrored += (mirrored.empty() ? "" : "/") + rank;
    }
    if (ep != "-") ep[0] = static_cast<char>('a' + 'h' - ep[0]);
    return mirrored + " " + side + " - " + ep + " " + halfmove + " " + fullmove;
}

}  // namespace

TEST(BucketedNetworkTest, MatchesPlainReference) {
    for (const Bucketed& set : bucketedSets()) {
        const auto bytes = set.file();
        NN::Network nn;
        ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

        int positions = 0;
        playRandomGames(12, [&](const Board& board) {
            if (positions++ % 5 != 0) return;
            ASSERT_EQ(nn.evaluate(board), referenceBucketed(set, board))
                << set.hidden << " " << board.toFen();
        });
    }
}

TEST(BucketedNetworkTest, IncrementalMatchesFromScratch) {
    for (const Bucketed& set : bucketedSets()) {
        const auto bytes = set.file();
        NN::Network nn;
        ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

        NN::Accumulator accumulator;
        int positions = 0, kingMoves = 0;
        Bitboard kings = 0;
        const Kinds kinds = playRandomGames(30, [&](const Board& board) {
            const Bitboard now = board.pieces(Colour::WHITE, PieceType::KING) |
                                 board.pieces(Colour::BLACK, PieceType::KING);
            kingMoves += now != kings;
            kings = now;
            if (++positions % 7 < 2) return;
            ASSERT_EQ(nn.evaluate(board, accumulator), nn.evaluate(board))
                << set.hidden << " " << board.toFen();
        });
        EXPECT_GT(kingMoves, 300);
        EXPECT_GT(kinds.castles, 0);
        EXPECT_GT(kinds.enPassants, 0);
        EXPECT_GT(kinds.promotions, 0);
        EXPECT_GT(kinds.nulls, 0);
    }
}

TEST(BucketedNetworkTest, MirroredPositionsScoreTheSame) {
    const auto bytes = randomBucketed(256, 4, 8, 100, 127).file();
    NN::Network nn;
    ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);

    playRandomGames(6, [&](const Board& board) {
        for (const std::string& fen :
             {mirrorFen(board.toFen()), fileMirrorFen(board.toFen())}) {
            Board mirror;
            ASSERT_TRUE(mirror.setFen(fen)) << fen;
            ASSERT_EQ(nn.evaluate(mirror), nn.evaluate(board)) << board.toFen() << " / " << fen;
        }
    });
}

TEST(BucketedNetworkTest, OneAccumulatorServesNetworksOfOtherSizes) {
    Board board;
    board.setStartingPosition();
    NN::Accumulator accumulator;
    for (const Bucketed& set : bucketedSets()) {
        const auto bytes = set.file();
        NN::Network nn;
        ASSERT_EQ(nn.loadFromMemory(bytes.data(), bytes.size()), NN::LoadResult::OK);
        accumulator.computed = false;
        EXPECT_EQ(nn.evaluate(board, accumulator), referenceBucketed(set, board));
    }
}

TEST(BucketedNetworkTest, RejectsBadSizesAndHeaders) {
    const Bucketed good = randomBucketed(256, 4, 8, 100, 127);
    NN::Network nn;
    auto load = [&nn](const std::vector<unsigned char>& bytes) {
        return nn.loadFromMemory(bytes.data(), bytes.size());
    };

    for (int delta : {-1, 1, -4, 4}) {
        auto bytes = good.file();
        bytes.resize(bytes.size() + delta);
        EXPECT_EQ(load(bytes), NN::LoadResult::BAD_SIZE) << delta;
    }
    auto truncated = good.file();
    truncated.resize(40);
    EXPECT_EQ(load(truncated), NN::LoadResult::BAD_SIZE);

    // Offsets of H, K, O and the first zone table entry
    for (auto [offset, value] : std::vector<std::pair<size_t, uint32_t>>{
             {8, 128}, {8, 0xFFFFFFFF}, {12, 0}, {12, 17}, {16, 0}, {16, 9}}) {
        auto bytes = good.file();
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
        EXPECT_EQ(load(bytes), NN::LoadResult::BAD_VALUE) << offset << " " << value;
    }
    auto badTable = good.file();
    badTable[20 + 31] = 4;
    EXPECT_EQ(load(badTable), NN::LoadResult::BAD_VALUE);

    EXPECT_FALSE(nn.isLoaded());
    EXPECT_EQ(load(good.file()), NN::LoadResult::OK);
}

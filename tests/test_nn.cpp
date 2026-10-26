#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <vector>

#include "board.hpp"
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

        // Layer 1 weights: 768 x 128 floats filled with 0.05f
        std::vector<float> l1W(NN::INPUT_FEATURES * NN::HIDDEN_NEURONS, 0.05f);
        out.write(reinterpret_cast<const char*>(l1W.data()), l1W.size() * sizeof(float));

        // Layer 1 biases: 128 floats filled with 0.0f
        std::vector<float> l1B(NN::HIDDEN_NEURONS, 0.0f);
        out.write(reinterpret_cast<const char*>(l1B.data()), l1B.size() * sizeof(float));

        // Layer 2 weights: 128 floats filled with 0.10f
        std::vector<float> l2W(NN::HIDDEN_NEURONS, 0.10f);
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
    // 32 active pieces -> hidden[h] = 0.0f + (32 * 0.05f) = 1.6f
    // ReLU(1.6f) = 1.6f
    // output = 15.0f + (128 * 1.6f * 0.10f) = 15.0f + 20.48f = 35.48f -> round to 35
    Board board;
    board.setStartingPosition();
    int score = nn.evaluate(board);
    EXPECT_EQ(score, 35);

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

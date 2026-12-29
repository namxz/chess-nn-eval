#include <gtest/gtest.h>

#include <sys/resource.h>
#include <unistd.h>

#include <csignal>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "quiet_filter.hpp"

namespace {

namespace fs = std::filesystem;
using quiet::Row;

// The piece placement of a FEN, the side to move being White
Row rowOf(std::string_view placement) {
    Row row;
    row.fill(768);
    size_t used = 0;
    int rank = 7;
    int file = 0;
    for (const char c : placement) {
        if (c == '/') {
            --rank;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += c - '0';
        } else {
            const size_t piece = std::string_view("PNBRQKpnbrqk").find(c);
            row[used++] = static_cast<uint16_t>(piece * 64 + static_cast<size_t>(rank * 8 + file++));
        }
    }
    return row;
}

const Row kQuiet = rowOf("4k3/8/8/8/8/8/4P3/4K3");
const Row kInCheck = rowOf("4k3/8/8/8/8/8/4r3/4K3");

std::string npy(const std::string& descr, const std::string& shape, const std::string& data,
                int version = 1, const std::string& order = "False") {
    std::string text = "{'descr': '" + descr + "', 'fortran_order': " + order +
                       ", 'shape': " + shape + ", }";
    const size_t start = version == 1 ? 10 : 12;
    text.resize(128 - start - 1, ' ');
    text += '\n';
    std::string file = "\x93NUMPY";
    file += {static_cast<char>(version), '\0', static_cast<char>(text.size()), '\0'};
    if (version != 1) file += {'\0', '\0'};
    return file + text + data;
}

std::string bytesOf(const std::vector<Row>& rows) {
    return {reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(Row)};
}

std::string bytesOf(const std::vector<int16_t>& scores) {
    return {reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(int16_t)};
}

std::string indicesFile(const std::vector<Row>& rows, int version = 1) {
    return npy("<u2", "(" + std::to_string(rows.size()) + ", 32)", bytesOf(rows), version);
}

std::string scoreFile(const std::vector<int16_t>& scores, int version = 1) {
    return npy("<i2", "(" + std::to_string(scores.size()) + ",)", bytesOf(scores), version);
}

void writeFile(const fs::path& path, const std::string& content) {
    std::ofstream(path, std::ios::binary) << content;
}

std::string readFile(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

class QuietFilterTest : public testing::Test {
protected:
    void SetUp() override {
        root_ = fs::temp_directory_path() /
                ("quiet_filter_" + std::to_string(::getpid()) + "_" +
                 testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(root_);
        fs::create_directories(in());
        fs::create_directories(out());
        writeInput({kQuiet, kInCheck}, {10, 20});
    }
    void TearDown() override { fs::remove_all(root_); }

    fs::path in() const { return root_ / "in"; }
    fs::path out() const { return root_ / "out"; }

    void writeInput(const std::vector<Row>& rows, const std::vector<int16_t>& scores,
                    int version = 1) {
        writeFile(in() / "indices.npy", indicesFile(rows, version));
        writeFile(in() / "score.npy", scoreFile(scores, version));
    }

    // Expects a failure whose message contains 'text' and that leaves no output
    void expectError(const std::string& text, const fs::path& target) {
        try {
            quiet::filter(in(), target, 2);
            ADD_FAILURE() << "no error: " << text;
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find(text), std::string::npos) << error.what();
        }
        EXPECT_TRUE(fs::is_empty(out()));
    }
    void expectError(const std::string& text) { expectError(text, out()); }

    fs::path root_;
};

}  // namespace

TEST(QuietPositionTest, KeepsAQuietPosition) {
    EXPECT_TRUE(quiet::isQuiet(kQuiet));
    EXPECT_TRUE(quiet::isQuiet(rowOf("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")));
}

TEST(QuietPositionTest, DropsCheckPromotionAndWinningCapture) {
    EXPECT_FALSE(quiet::isQuiet(kInCheck));
    EXPECT_FALSE(quiet::isQuiet(rowOf("8/P7/8/8/8/8/k7/4K3")));     // Quiet promotion
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/P7/8/8/8/8/6b1/4K3")));  // Onto a guarded square
    EXPECT_FALSE(quiet::isQuiet(rowOf("1r2k3/P7/8/8/8/8/8/4K3")));  // With capture
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/8/8/3q4/4P3/8/8/4K3")));
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/8/8/3n4/8/8/8/3RK3")));  // Undefended piece
}

TEST(QuietPositionTest, KeepsEqualAndLosingCaptures) {
    EXPECT_TRUE(quiet::isQuiet(rowOf("4k3/8/2p5/3p4/4P3/8/8/4K3")));  // Pawn for pawn
    EXPECT_TRUE(quiet::isQuiet(rowOf("4k3/8/4p3/3p4/8/8/8/3QK3")));   // Queen for pawn
}

// The pawns may just have met by a double push, but a row cannot say so: the
// position stays, though exd6 en passant could be on
TEST(QuietPositionTest, KeepsAPositionWithOnlyAPossibleEnPassantCapture) {
    EXPECT_TRUE(quiet::isQuiet(rowOf("4k3/8/8/3pP3/8/8/8/4K3")));
}

TEST(QuietPositionTest, DropsIllegalPositions) {
    EXPECT_FALSE(quiet::isQuiet(rowOf("8/8/8/8/8/8/8/4K3")));         // No black king
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/8/8/8/8/8/8/P3K3")));      // Pawn on rank 1
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/4R3/8/8/8/8/8/4K3")));     // Black in check
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/8/8/8/8/P7/PPPPPPPP/4K3")));  // Nine pawns
    EXPECT_FALSE(quiet::isQuiet(rowOf("4k3/8/8/8/8/N7/NNNNNNNN/RNBQKBNR")));  // 17 pieces
}

TEST_F(QuietFilterTest, KeepsRowsUnchangedAndInOrderForAnyThreadCount) {
    std::vector<Row> rows(quiet::kBlockRows + 100, kInCheck);
    std::vector<int16_t> scores(rows.size(), 0);
    std::vector<Row> expectedRows;
    std::vector<int16_t> expectedScores;
    for (size_t i = 0; i < rows.size(); i += i + 200 < rows.size() ? 97 : 1) {
        rows[i] = kQuiet;
        rows[i][3] = static_cast<uint16_t>(768 + i % 1000);  // Unused slots are copied too
        scores[i] = static_cast<int16_t>(i % 30000);
        expectedRows.push_back(rows[i]);
        expectedScores.push_back(scores[i]);
    }
    writeInput(rows, scores);

    for (const unsigned threads : {1U, 3U, 8U}) {
        const quiet::Counts counts = quiet::filter(in(), out(), threads);
        EXPECT_EQ(counts.rows, rows.size());
        EXPECT_EQ(counts.kept, expectedRows.size());
        EXPECT_TRUE(readFile(out() / "indices.npy") == indicesFile(expectedRows)) << threads;
        EXPECT_TRUE(readFile(out() / "score.npy") == scoreFile(expectedScores)) << threads;
        EXPECT_EQ(std::distance(fs::directory_iterator(out()), fs::directory_iterator{}), 2);
    }
}

TEST_F(QuietFilterTest, ReadsVersionTwoAndEmptyData) {
    writeInput({kQuiet, kInCheck}, {10, 20}, 2);
    EXPECT_EQ(quiet::filter(in(), out(), 2).kept, 1U);
    EXPECT_EQ(readFile(out() / "score.npy"), scoreFile({10}));

    writeInput({}, {});
    EXPECT_EQ(quiet::filter(in(), out(), 2).rows, 0U);
    EXPECT_EQ(readFile(out() / "indices.npy"), indicesFile({}));
}

TEST_F(QuietFilterTest, RejectsDamagedInput) {
    const fs::path indices = in() / "indices.npy";
    const std::string good = readFile(indices);
    const std::string data(128, '\0');

    fs::remove(indices);
    expectError("indices.npy: No such file");
    const struct {
        std::string content;
        const char* message;
    } cases[] = {
        {"", "empty"},
        {"not a numpy file", "not a .npy"},
        {good.substr(0, 40), "truncated header"},
        {good.substr(0, good.size() - 1), "truncated or too long"},
        {good + "x", "truncated or too long"},
        {npy("<u2", "(2, 32)", data, 3), "version"},
        {npy("<i4", "(2, 32)", data), "dtype"},
        {npy("<u2", "(2, 16)", data), "shape"},
        {npy("<u2", "(128,)", data), "shape"},
        {npy("<u2", "(2, 32)", data, 1, "True"), "Fortran"},
    };
    for (const auto& c : cases) {
        writeFile(indices, c.content);
        expectError(c.message);
    }

    writeFile(indices, good);
    writeFile(in() / "score.npy", scoreFile({1, 2, 3}));
    expectError("indices.npy has 2 rows, score.npy 3");
}

TEST_F(QuietFilterTest, NeverOverwritesTheInput) {
    const std::string before = readFile(in() / "indices.npy");
    expectError("does not exist", root_ / "missing");
    expectError("is the input folder", in() / ".");

    fs::create_hard_link(in() / "indices.npy", out() / "indices.npy");
    EXPECT_THROW(quiet::filter(in(), out(), 1), std::exception);
    EXPECT_EQ(readFile(in() / "indices.npy"), before);
}

TEST_F(QuietFilterTest, LeavesTheFilesOfARunInProgressAlone) {
    std::ofstream(out() / "score.npy.tmp") << "half";
    EXPECT_THROW(quiet::filter(in(), out(), 1), std::exception);
    EXPECT_EQ(readFile(out() / "score.npy.tmp"), "half");
    EXPECT_EQ(std::distance(fs::directory_iterator(out()), fs::directory_iterator{}), 1);
}

TEST_F(QuietFilterTest, RejectsAFolderWithResultsOfOtherRows) {
    std::ofstream(out() / "result.npy") << "old";
    EXPECT_THROW(quiet::filter(in(), out(), 1), std::exception);
    EXPECT_FALSE(fs::exists(out() / "indices.npy"));
}

TEST_F(QuietFilterTest, ReportsAFailedWriteAndLeavesNoOutput) {
    writeInput(std::vector<Row>(1000, kQuiet), std::vector<int16_t>(1000, 0));
    rlimit old{};
    ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &old), 0);
    const auto handler = std::signal(SIGXFSZ, SIG_IGN);  // So that the write just fails
    const rlimit small{1000, old.rlim_max};
    ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &small), 0);
    expectError(std::strerror(EFBIG));
    setrlimit(RLIMIT_FSIZE, &old);
    std::signal(SIGXFSZ, handler);
}

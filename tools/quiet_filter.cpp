#include "quiet_filter.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "movegen.hpp"
#include "see.hpp"

static_assert(std::endian::native == std::endian::little, "the .npy data is little-endian");

namespace quiet {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kMagic = "\x93NUMPY";
constexpr size_t kOutputHeader = 128;  // What numpy writes for these shapes

[[noreturn]] void fail(const fs::path& path, const std::string& what) {
    throw std::runtime_error(path.string() + ": " + what);
}

[[noreturn]] void failErrno(const fs::path& path) { fail(path, std::strerror(errno)); }

// A .npy file of rows of 'rowBytes' bytes, mapped read-only
class Input {
public:
    // 'tail' is what follows the number of rows in the shape
    Input(const fs::path& path, std::string_view descr, std::string_view tail, size_t rowBytes) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) failErrno(path);
        struct stat info {};
        const bool regular = ::fstat(fd, &info) == 0 && S_ISREG(info.st_mode);
        size_ = regular ? static_cast<size_t>(info.st_size) : 0;
        void* map = size_ > 0 ? ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (map == MAP_FAILED) fail(path, "empty or not a readable file");
        map_ = static_cast<const char*>(map);
        try {
            parse(path, descr, tail, rowBytes);
        } catch (...) {
            ::munmap(map, size_);
            throw;
        }
    }
    ~Input() { ::munmap(const_cast<char*>(map_), size_); }
    Input(const Input&) = delete;
    Input& operator=(const Input&) = delete;

    size_t rows() const { return rows_; }
    const char* row(size_t i) const { return data_ + i * rowBytes_; }

private:
    void parse(const fs::path& path, std::string_view descr, std::string_view tail,
               size_t rowBytes) {
        const std::string_view file(map_, size_);
        if (file.size() < 10 || !file.starts_with(kMagic)) fail(path, "not a .npy file");
        const int version = file[6];
        if (version != 1 && version != 2) fail(path, "unsupported .npy version");
        // The header's length has 2 bytes in version 1 and 4 in version 2
        const size_t start = version == 1 ? 10 : 12;
        uint32_t length = 0;
        if (file.size() >= start) std::memcpy(&length, map_ + 8, start - 8);
        if (file.size() < start || file.size() - start < length) fail(path, "truncated header");
        const std::string_view header = file.substr(start, length);

        const auto value = [&](std::string_view key) {
            size_t at = header.find(key);
            if (at == std::string_view::npos) fail(path, "bad .npy header");
            at = std::min(header.find_first_not_of(' ', at + key.size()), header.size());
            return header.substr(at);
        };
        if (!value("'descr':").starts_with("'" + std::string(descr) + "'")) {
            fail(path, "dtype is not " + std::string(descr));
        }
        if (!value("'fortran_order':").starts_with("False")) fail(path, "is in Fortran order");
        const std::string_view shape = value("'shape':");
        const char* end = shape.data() + shape.size();
        const auto [last, error] =
            std::from_chars(shape.data() + std::min<size_t>(1, shape.size()), end, rows_);
        if (!shape.starts_with('(') || error != std::errc{} ||
            !std::string_view(last, end).starts_with(tail)) {
            fail(path, "shape is not (rows" + std::string(tail));
        }

        const size_t bytes = file.size() - start - length;
        if (bytes % rowBytes != 0 || bytes / rowBytes != rows_) {
            fail(path, "truncated or too long for " + std::to_string(rows_) + " rows");
        }
        data_ = map_ + start + length;
        rowBytes_ = rowBytes;
    }

    const char* map_{nullptr};
    const char* data_{nullptr};
    size_t size_{0};
    size_t rows_{0};
    size_t rowBytes_{0};
};

// A .npy file being written under a temporary name
class Output {
public:
    Output(const fs::path& path, const char* descr, const char* tail)
        : path_(path), partial_(path.string() + ".tmp"), descr_(descr), tail_(tail) {
        file_ = std::fopen(partial_.c_str(), "wbx");  // Never the file of another run
        if (!file_ && errno == EEXIST) {
            fail(partial_, "exists: another run is writing it, or was killed (then delete it)");
        }
        if (!file_) failErrno(partial_);
        writeHeader(0);
    }
    ~Output() {
        if (file_) std::fclose(file_);
        std::error_code ignored;
        fs::remove(partial_, ignored);  // Gone already after commit()
    }
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;

    void write(const void* data, size_t bytes) {
        if (std::fwrite(data, 1, bytes, file_) != bytes) failErrno(partial_);
    }
    // The header's length is fixed, so the number of rows can be filled in last
    void close(size_t rows) {
        if (std::fseek(file_, 0, SEEK_SET) != 0) failErrno(partial_);
        writeHeader(rows);
        const int result = std::fclose(file_);
        file_ = nullptr;
        if (result != 0) failErrno(partial_);
    }
    void commit() { fs::rename(partial_, path_); }

private:
    void writeHeader(size_t rows) {
        std::string header(kMagic);
        header += {'\1', '\0', static_cast<char>(kOutputHeader - 10), '\0'};
        header += std::string("{'descr': '") + descr_ + "', 'fortran_order': False, 'shape': (" +
                  std::to_string(rows) + tail_ + ", }";
        header.resize(kOutputHeader - 1, ' ');
        header += '\n';
        write(header.data(), header.size());
    }

    fs::path path_;
    fs::path partial_;
    const char* descr_;
    const char* tail_;
    std::FILE* file_{nullptr};
};

// By files as well as folders, so that no link leads an output back to the input
void checkFolders(const fs::path& in, const fs::path& out) {
    if (!fs::is_directory(out)) fail(out, "output folder does not exist");
    std::error_code missing;
    if (fs::equivalent(in, out, missing)) fail(out, "output folder is the input folder");
    // The trainer would pair these results with the wrong rows
    if (fs::exists(out / "result.npy")) fail(out / "result.npy", "belongs to other data");
    for (const char* source : {"indices.npy", "score.npy"}) {
        for (const char* target : {"indices.npy", "score.npy", "indices.npy.tmp",
                                   "score.npy.tmp"}) {
            if (fs::equivalent(in / source, out / target, missing)) {
                fail(out / target, "is an input file");
            }
        }
    }
}

Board emptyBoard() {
    Board board;
    board.setFen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");  // White to move, no castling
    board.removePiece(Square::SQ_E1);
    board.removePiece(Square::SQ_E8);
    return board;
}

}  // namespace

bool isQuiet(const Row& row) {
    static const Board empty = emptyBoard();
    Board board = empty;
    for (const uint16_t feature : row) {
        if (feature >= 12 * 64) break;
        board.putPiece(static_cast<Piece>(feature / 64), static_cast<Square>(feature % 64));
    }

    constexpr Bitboard kBackRanks = 0xFF000000000000FFULL;
    if (board.pieces(PieceType::PAWN) & kBackRanks) return false;
    for (const Colour c : {Colour::WHITE, Colour::BLACK}) {
        if (popcount(board.pieces(c, PieceType::KING)) != 1 ||
            popcount(board.pieces(c, PieceType::PAWN)) > 8 || popcount(board.pieces(c)) > 16) {
            return false;
        }
        if (isInCheck(board, c)) return false;  // Black in check: not a legal position
    }

    MoveList moves;
    generateCaptures(board, moves);  // Promotions without a capture are among them
    return std::none_of(moves.begin(), moves.end(), [&](Move m) {
        return m.isPromotion() || see(board, m, 1);
    });
}

Counts filter(const fs::path& in, const fs::path& out, unsigned threads) {
    const Input indices(in / "indices.npy", "<u2", ", 32)", sizeof(Row));
    const Input score(in / "score.npy", "<i2", ",)", sizeof(int16_t));
    if (indices.rows() != score.rows()) {
        fail(in, "indices.npy has " + std::to_string(indices.rows()) + " rows, score.npy " +
                     std::to_string(score.rows()));
    }
    checkFolders(in, out);
    Output keptIndices(out / "indices.npy", "<u2", ", 32)");
    Output keptScore(out / "score.npy", "<i2", ",)");

    threads = std::max(threads, 1U);
    std::vector<uint8_t> keep(kBlockRows);
    size_t kept = 0;
    for (size_t first = 0; first < indices.rows(); first += kBlockRows) {
        const size_t count = std::min(kBlockRows, indices.rows() - first);
        {
            std::vector<std::jthread> workers;  // Joined at the end of this scope
            for (unsigned t = 0; t < threads; ++t) {
                workers.emplace_back([&, t] {
                    for (size_t i = count * t / threads; i < count * (t + 1) / threads; ++i) {
                        Row row;
                        std::memcpy(row.data(), indices.row(first + i), sizeof row);
                        keep[i] = isQuiet(row);
                    }
                });
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (!keep[i]) continue;
            keptIndices.write(indices.row(first + i), sizeof(Row));
            keptScore.write(score.row(first + i), sizeof(int16_t));
            ++kept;
        }
    }

    keptIndices.close(kept);
    keptScore.close(kept);
    fs::remove(out / "score.npy");  // If this stops half-way, old scores must not meet new rows
    keptIndices.commit();
    keptScore.commit();
    return {indices.rows(), kept};
}

}  // namespace quiet

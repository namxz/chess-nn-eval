#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#include "move.hpp"
#include "types.hpp"
#include "uci.hpp"

// -----------------------------------------------------------------------------
// Test 1: Move to UCI String Formatting
// -----------------------------------------------------------------------------
TEST(UCITest, MoveFormatting) {
    Move quiet(Square::SQ_E2, Square::SQ_E4, MoveFlag::DOUBLE_PAWN_PUSH);
    EXPECT_EQ(UCI::moveToUci(quiet), "e2e4");

    Move knight(Square::SQ_G1, Square::SQ_F3, MoveFlag::QUIET);
    EXPECT_EQ(UCI::moveToUci(knight), "g1f3");

    Move promo(Square::SQ_E7, Square::SQ_E8, MoveFlag::PROMOTION_QUEEN);
    EXPECT_EQ(UCI::moveToUci(promo), "e7e8q");

    Move promoKnight(Square::SQ_A7, Square::SQ_B8, MoveFlag::PROMOTION_KNIGHT_CAPTURE);
    EXPECT_EQ(UCI::moveToUci(promoKnight), "a7b8n");

    EXPECT_EQ(UCI::moveToUci(Move{}), "0000"); // Null move
}

// -----------------------------------------------------------------------------
// Test 2: Handshake & Synchronization Commands ('uci', 'isready')
// -----------------------------------------------------------------------------
TEST(UCITest, HandshakeAndSync) {
    UCI uci;

    // Test 'uci' command
    std::ostringstream uciOut;
    uci.processCommand("uci", uciOut);
    std::string response = uciOut.str();

    EXPECT_NE(response.find("id name chess-nn-eval"), std::string::npos);
    EXPECT_NE(response.find("id author namxz"), std::string::npos);
    EXPECT_NE(response.find("uciok"), std::string::npos);

    // Test 'isready' command
    std::ostringstream readyOut;
    uci.processCommand("isready", readyOut);
    EXPECT_NE(readyOut.str().find("readyok"), std::string::npos);
}

// -----------------------------------------------------------------------------
// Test 3: Position Setup & Go Command
// -----------------------------------------------------------------------------
TEST(UCITest, PositionAndGo) {
    UCI uci;

    // Send: position startpos moves e2e4 e7e5
    uci.processCommand("position startpos moves e2e4 e7e5");

    // After 1. e4 e5, White's pawn is on e4, Black's on e5, side to move is White
    EXPECT_EQ(uci.board().pieceAt(Square::SQ_E4), Piece::W_PAWN);
    EXPECT_EQ(uci.board().pieceAt(Square::SQ_E5), Piece::B_PAWN);
    EXPECT_EQ(uci.board().sideToMove(), Colour::WHITE);

    // Send: go depth 1
    std::ostringstream goOut;
    uci.processCommand("go depth 1", goOut);
    std::string searchOutput = goOut.str();

    // Must return an info line and a valid bestmove
    EXPECT_NE(searchOutput.find("info depth 1"), std::string::npos);
    EXPECT_NE(searchOutput.find("bestmove "), std::string::npos);

    // The info line ends with the principal variation, which starts with the best move
    const size_t best = searchOutput.find("bestmove ");
    const std::string bestMove = searchOutput.substr(best + 9, searchOutput.find('\n', best) - best - 9);
    EXPECT_NE(searchOutput.find(" pv " + bestMove + "\n"), std::string::npos) << searchOutput;
}

// -----------------------------------------------------------------------------
// Test 4: Quit Command Terminates Event Loop
// -----------------------------------------------------------------------------
TEST(UCITest, QuitTerminatesLoop) {
    UCI uci;
    EXPECT_FALSE(uci.isQuit());

    // Simulate input stream sending "quit"
    std::istringstream in("quit\n");
    std::ostringstream out;
    uci.loop(in, out);

    EXPECT_TRUE(uci.isQuit());
}

// -----------------------------------------------------------------------------
// Time management
// -----------------------------------------------------------------------------
TEST(UCITest, ClockLimitsStayWithinTheClock) {
    SearchLimits normal = UCI::clockLimits(64, 60'000, 600);  // Budget 2400 + 450
    EXPECT_EQ(normal.softMs, 1425);
    EXPECT_EQ(normal.hardMs, 8550);

    SearchLimits increment = UCI::clockLimits(64, 3'000, 5'000);
    EXPECT_EQ(increment.hardMs, 1000);  // A third of the clock, not three budgets
    EXPECT_EQ(increment.softMs, 1000);

    for (long long remaining : {-5000LL, 0LL, 1LL, 20LL, 40LL, 100LL}) {
        SearchLimits limits = UCI::clockLimits(64, remaining, 1000);
        EXPECT_GE(limits.softMs, 1) << remaining;
        EXPECT_GE(limits.hardMs, limits.softMs) << remaining;
        EXPECT_LE(limits.hardMs, std::max(remaining - 30, 1LL)) << remaining;
    }

    constexpr long long kMax = std::numeric_limits<long long>::max();
    SearchLimits huge = UCI::clockLimits(64, kMax, kMax);
    EXPECT_GT(huge.softMs, 0);
    EXPECT_GE(huge.hardMs, huge.softMs);
}

TEST(UCITest, MoveTimeUsesTheTimeAskedFor) {
    SearchLimits limits = UCI::moveTimeLimits(64, 200);
    EXPECT_EQ(limits.hardMs, 190);
    EXPECT_EQ(limits.softMs, 190);
    EXPECT_EQ(UCI::moveTimeLimits(64, 1).hardMs, 1);
}

TEST(UCITest, GoKeepsToTheClock) {
    UCI uci;
    uci.processCommand(
        "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

    // A negative clock is still a clock: move at once rather than to a fixed depth
    for (const char* command : {"go movetime 100", "go wtime -10 btime -10"}) {
        std::ostringstream out;
        const auto start = std::chrono::steady_clock::now();
        uci.processCommand(command, out);
        const auto elapsed = std::chrono::steady_clock::now() - start;

        EXPECT_NE(out.str().find("bestmove "), std::string::npos) << command;
        EXPECT_LT(elapsed, std::chrono::milliseconds(600)) << command;
        if (std::string(command).find("wtime") != std::string::npos) {
            EXPECT_EQ(out.str().find("info depth 4 "), std::string::npos) << out.str();
        } else {
            EXPECT_GE(elapsed, std::chrono::milliseconds(90)) << out.str();
        }
    }
}

// -----------------------------------------------------------------------------
// Hash option
// -----------------------------------------------------------------------------
TEST(UCITest, AnnouncesHashOption) {
    UCI uci;
    std::ostringstream out;
    uci.processCommand("uci", out);
    EXPECT_NE(out.str().find("option name Hash type spin default 16 min 1 max 1024\n"),
              std::string::npos)
        << out.str();
}

TEST(UCITest, SetOptionResizesHash) {
    UCI uci;
    const size_t initial = uci.hashEntries();

    uci.processCommand("setoption name Hash value 1");
    const size_t small = uci.hashEntries();
    EXPECT_LT(small, initial);

    uci.processCommand("setoption name hASH value 4");
    EXPECT_EQ(uci.hashEntries(), small * 4);

    for (const char* ignored :
         {"setoption name Hash value abc", "setoption name Hash value 8x",
          "setoption name Hash value", "setoption name Hash", "setoption",
          "setoption name Threads value 8", "setoption name Hash value 99999999999999999999"}) {
        uci.processCommand(ignored);
        EXPECT_EQ(uci.hashEntries(), small * 4) << ignored;
    }

    for (const char* low : {"setoption name Hash value 0", "setoption name Hash value -3"}) {
        uci.processCommand("setoption name Hash value 4");
        uci.processCommand(low);
        EXPECT_EQ(uci.hashEntries(), small) << low;
    }
}

// -----------------------------------------------------------------------------
// Protocol details
// -----------------------------------------------------------------------------
namespace {

std::string run(UCI& uci, const std::string& command) {
    std::ostringstream out;
    uci.processCommand(command, out);
    return out.str();
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

// Bare kings: every move is an instant draw, so any depth is quick
constexpr const char* kBareKings = "position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1";

}  // namespace

TEST(UCITest, ReportsMateInMoves) {
    UCI uci;
    run(uci, "position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    std::string out = run(uci, "go depth 3");
    EXPECT_TRUE(has(out, " score mate 1 ")) << out;

    run(uci, "position fen 7k/R7/8/8/8/8/8/1R5K b - - 0 1");
    out = run(uci, "go depth 2");
    EXPECT_TRUE(has(out, " score mate -1 ")) << out;
}

TEST(UCITest, GivenDepthAndNodesAreHonoured) {
    UCI uci;
    run(uci, kBareKings);
    std::string out = run(uci, "go depth 64");
    EXPECT_TRUE(has(out, "info depth 64 ")) << out;
    out = run(uci, "go infinite");
    EXPECT_TRUE(has(out, "info depth 4 ")) << out;

    run(uci, "position startpos");
    out = run(uci, "go nodes 30000");
    EXPECT_TRUE(has(out, " nodes 30000 ")) << out;
}

TEST(UCITest, BadDepthStillGivesAMove) {
    UCI uci;
    for (const char* command : {"go depth 0", "go depth -3", "go depth x"}) {
        const std::string out = run(uci, command);
        EXPECT_TRUE(has(out, "info depth 1 ")) << command << '\n' << out;
        EXPECT_FALSE(has(out, "bestmove 0000")) << command;
    }
    run(uci, "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    EXPECT_TRUE(has(run(uci, "go depth 1"), "bestmove 0000"));
}

TEST(UCITest, StopsAtTheFirstIllegalMove) {
    UCI uci;
    const std::string out = run(uci, "position startpos moves e2e4 e2e4 e7e5");
    EXPECT_EQ(out, "info string illegal move e2e4\n");
    EXPECT_EQ(uci.board().pieceAt(Square::SQ_E7), Piece::B_PAWN);
}

TEST(UCITest, ReportsAnInvalidFen) {
    UCI uci;
    run(uci, "position startpos moves e2e4");
    const std::string before = uci.board().toFen();
    const std::string out = run(uci, "position fen nonsense moves e7e5");
    EXPECT_TRUE(has(out, "info string invalid fen")) << out;
    EXPECT_EQ(uci.board().toFen(), before);
}

TEST(UCITest, HugeClockDoesNotOverflow) {
    UCI uci;
    run(uci, kBareKings);
    const std::string out = run(uci,
                                "go wtime 9223372036854775807 btime 9223372036854775807 "
                                "winc 9223372036854775807 binc 9223372036854775807");
    EXPECT_TRUE(has(out, "info depth 64 ")) << out;  // No limit wrapped around to "now"
}

// -----------------------------------------------------------------------------
// EvalFile option and eval command
// -----------------------------------------------------------------------------
TEST(UCITest, EvalFileLoadsAndKeepsTheOldNetworkOnFailure) {
    const std::string good = "test eval file.bin";  // Paths may contain spaces
    const std::string bad = "test_eval_bad.bin";
    {
        std::vector<char> bytes(NN::WEIGHTS_FILE_SIZE, 0);
        const uint32_t header[2] = {NN::MAGIC_HEADER, NN::WEIGHTS_VERSION};
        const float bias = 42.0f;
        std::memcpy(bytes.data(), header, sizeof(header));
        std::memcpy(bytes.data() + bytes.size() - sizeof(bias), &bias, sizeof(bias));
        std::ofstream(good, std::ios::binary).write(bytes.data(), bytes.size());
        std::ofstream(bad, std::ios::binary).write(bytes.data(), bytes.size() - 1);
    }

    UCI uci;
    auto run = [&uci](const std::string& command) {
        std::ostringstream out;
        uci.processCommand(command, out);
        return out.str();
    };
    EXPECT_NE(run("uci").find("option name EvalFile type string default weights.bin\n"),
              std::string::npos);

    // Classical evaluation, side to move's view: White is a queen up
    run("position fen 4k3/7p/8/8/8/8/8/3QK3 b - - 0 1");
    const std::string classical = run("eval");
    EXPECT_EQ(classical.rfind("eval -", 0), 0u) << classical;
    EXPECT_NE(run("setoption name EvalFile value no_such_file.bin").find("info string "),
              std::string::npos);
    EXPECT_EQ(run("eval"), classical);

    EXPECT_EQ(run("setoption name evalFILE value " + good + " "), "");
    EXPECT_EQ(run("eval"), "eval 42\n");

    for (const std::string& path : {bad, std::string("no_such_file.bin"), std::string(),
                                    std::string(".")}) {  // A directory opens, but reading throws
        EXPECT_NE(run("setoption name EvalFile value " + path).find("info string "),
                  std::string::npos)
            << path;
        EXPECT_EQ(run("eval"), "eval 42\n") << path;
    }

    std::filesystem::remove(good);
    std::filesystem::remove(bad);
}

TEST(UCITest, AnEmptyClockIsCountedInNodes) {
    EXPECT_GT(UCI::clockLimits(64, 0, 100).nodes, 0);
    EXPECT_GT(UCI::clockLimits(64, -10, 0).nodes, 0);
    EXPECT_EQ(UCI::clockLimits(64, 1, 0).nodes, 0);
    EXPECT_EQ(UCI::clockLimits(64, 60'000, 0).nodes, 0);
}

// The soft limit follows the search, but never past the hard limit of the clock
TEST(UCITest, ScaledSoftLimitStaysWithinTheHardLimit) {
    for (long long remaining : {-5LL, 0LL, 1LL, 31LL, 100LL, 3'000LL, 10'000LL, 600'000LL,
                                std::numeric_limits<long long>::max()}) {
        for (long long increment : {0LL, 100LL, 5'000LL}) {
            const SearchLimits limits = UCI::clockLimits(64, remaining, increment);
            for (int stable : {0, 2, 4, 60}) {
                for (double share : {0.0, 0.5, 1.0}) {
                    for (int drop : {-500, 0, 50, 100'000}) {
                        const long long soft = Search::scaledSoftLimit(
                            limits.softMs, limits.hardMs, stable, share, drop);
                        ASSERT_GE(soft, 1) << remaining;
                        ASSERT_LE(soft, limits.hardMs) << remaining;
                        ASSERT_LE(soft, std::max(remaining / 3, 1LL)) << remaining;
                    }
                }
            }
        }
    }
}

TEST(UCITest, SoftLimitGrowsWithDoubtAndShrinksWhenSettled) {
    const auto soft = [](int stable, double share, int drop) {
        return Search::scaledSoftLimit(1000, 100'000, stable, share, drop);
    };
    EXPECT_GT(soft(0, 0.5, 0), soft(4, 0.5, 0));
    EXPECT_GT(soft(2, 0.2, 0), soft(2, 0.9, 0));
    EXPECT_GT(soft(2, 0.5, 80), soft(2, 0.5, 0));
    EXPECT_LT(soft(4, 1.0, 0), 1000);
    EXPECT_EQ(Search::scaledSoftLimit(500, 500, 4, 1.0, 0), 500);  // movetime
    EXPECT_EQ(Search::scaledSoftLimit(0, 0, 0, 0.0, 0), 0);        // Untimed
}

// -----------------------------------------------------------------------------
// Commands during a search, which only loop() reads
// -----------------------------------------------------------------------------
namespace {

// Input that blocks until the test sends the next line
class LineInput : public std::streambuf {
public:
    void send(const std::string& line) {
        std::scoped_lock lock(mutex_);
        pending_ += line + "\n";
        ready_.notify_all();
    }
    void close() {
        std::scoped_lock lock(mutex_);
        closed_ = true;
        ready_.notify_all();
    }

private:
    int_type underflow() override {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return closed_ || !pending_.empty(); });
        if (pending_.empty()) return traits_type::eof();
        current_ = std::move(pending_);
        pending_.clear();
        setg(current_.data(), current_.data(), current_.data() + current_.size());
        return traits_type::to_int_type(current_.front());
    }

    std::mutex mutex_{};
    std::condition_variable ready_{};
    std::string pending_{};
    std::string current_{};
    bool closed_{false};
};

// Output the test may read while the engine writes
class SharedOutput : public std::streambuf {
public:
    std::string text() {
        std::scoped_lock lock(mutex_);
        return text_;
    }
    // The bound only keeps a broken engine from hanging the test
    bool waitFor(const std::string& part, int count = 1) {
        std::unique_lock lock(mutex_);
        return written_.wait_for(lock, std::chrono::seconds(60), [&] {
            int found = 0;
            for (size_t at = text_.find(part); at != std::string::npos;
                 at = text_.find(part, at + 1)) {
                ++found;
            }
            return found >= count;
        });
    }

private:
    std::streamsize xsputn(const char* data, std::streamsize size) override {
        std::scoped_lock lock(mutex_);
        text_.append(data, static_cast<size_t>(size));
        written_.notify_all();
        return size;
    }
    int_type overflow(int_type c) override {
        const char byte = traits_type::to_char_type(c);
        xsputn(&byte, 1);
        return c;
    }

    std::mutex mutex_{};
    std::condition_variable written_{};
    std::string text_{};
};

// An engine reading its commands on a thread of its own, as from a GUI
struct Gui {
    UCI uci;
    LineInput input;
    SharedOutput output;
    std::istream in{&input};
    std::ostream out{&output};
    std::thread engine{[this] { uci.loop(in, out); }};

    ~Gui() {
        input.send("stop\nquit");
        input.close();
        engine.join();
    }
    void send(const std::string& line) { input.send(line); }
    bool waitFor(const std::string& part, int count = 1) { return output.waitFor(part, count); }
};

int countOf(const std::string& text, const std::string& part) {
    int found = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) {
        ++found;
    }
    return found;
}

// The move of the last bestmove line
std::string lastBestMove(const std::string& text) {
    std::istringstream line(text.substr(text.rfind("bestmove ") + 9));
    std::string move;
    line >> move;
    return move;
}

// Long enough for a move that is not being held back to show up. A slow machine can only
// make a check after it pass, never fail
void giveTimeToAnswer() { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }

}  // namespace

TEST(UCITest, StopEndsAnInfiniteSearch) {
    Gui gui;
    gui.send("position startpos");
    gui.send("go infinite");
    ASSERT_TRUE(gui.waitFor("info depth 6 ")) << gui.output.text();
    gui.send("isready");
    ASSERT_TRUE(gui.waitFor("readyok")) << gui.output.text();
    EXPECT_FALSE(has(gui.output.text(), "bestmove")) << gui.output.text();

    gui.send("stop");
    gui.send("isready");
    ASSERT_TRUE(gui.waitFor("readyok", 2));
    const std::string out = gui.output.text();
    ASSERT_EQ(countOf(out, "bestmove "), 1) << out;
    EXPECT_FALSE(gui.uci.parseMove(lastBestMove(out)).isNull()) << out;
}

TEST(UCITest, AStopSentRightAfterGoIsNotLost) {
    Gui gui;
    for (int i = 1; i <= 20; ++i) {
        gui.send("go infinite\nstop");
        ASSERT_TRUE(gui.waitFor("bestmove ", i)) << i;
    }
    EXPECT_FALSE(has(gui.output.text(), "bestmove 0000"));
}

TEST(UCITest, InfiniteHoldsTheMoveAfterTheSearchIsOver) {
    Gui gui;
    gui.send(kBareKings);
    gui.send("go infinite");
    ASSERT_TRUE(gui.waitFor("info depth 64 "));  // No depth is left to search
    giveTimeToAnswer();
    EXPECT_FALSE(has(gui.output.text(), "bestmove"));
    gui.send("stop");
    ASSERT_TRUE(gui.waitFor("bestmove "));

    gui.send("position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    gui.send("go infinite");
    ASSERT_TRUE(gui.waitFor(" score mate 1 "));
    giveTimeToAnswer();
    EXPECT_EQ(countOf(gui.output.text(), "bestmove "), 1);
    gui.send("stop");
    ASSERT_TRUE(gui.waitFor("bestmove a1a8"));
}

TEST(UCITest, ANewPositionStopsTheSearchFirst) {
    Gui gui;
    gui.send("position startpos");
    gui.send("go infinite");
    gui.send("position startpos moves e2e4");
    ASSERT_TRUE(gui.waitFor("bestmove "));
    gui.send("go depth 3");
    ASSERT_TRUE(gui.waitFor("bestmove ", 2));
    EXPECT_EQ(gui.uci.board().pieceAt(Square::SQ_E4), Piece::W_PAWN);
    const std::string out = gui.output.text();
    EXPECT_FALSE(gui.uci.parseMove(lastBestMove(out)).isNull()) << out;
    EXPECT_FALSE(has(out, "illegal")) << out;
}

TEST(UCITest, PonderingWaitsForPonderhit) {
    Gui gui;
    gui.send("position startpos moves e2e4 e7e5");
    gui.send("go ponder wtime 1000 btime 1000");  // At most 120 ms once the clock runs
    ASSERT_TRUE(gui.waitFor("info depth 6 "));
    giveTimeToAnswer();
    EXPECT_FALSE(has(gui.output.text(), "bestmove"));
    gui.send("ponderhit");
    ASSERT_TRUE(gui.waitFor("bestmove "));
    ASSERT_TRUE(gui.waitFor(" ponder ")) << gui.output.text();

    gui.send(kBareKings);
    gui.send("go ponder depth 2");  // Over at once, and still waiting
    ASSERT_TRUE(gui.waitFor("info depth 2 ", 2));
    giveTimeToAnswer();
    EXPECT_EQ(countOf(gui.output.text(), "bestmove "), 1);
    gui.send("ponderhit");
    ASSERT_TRUE(gui.waitFor("bestmove ", 2));
}

TEST(UCITest, PonderhitEndsASearchWithoutLimits) {
    Gui gui;
    gui.send("go ponder");
    ASSERT_TRUE(gui.waitFor("info depth 6 "));
    EXPECT_FALSE(has(gui.output.text(), "bestmove"));
    gui.send("ponderhit");
    ASSERT_TRUE(gui.waitFor("bestmove "));
}

TEST(UCITest, ASingleCommandIgnoresInfiniteAndPonder) {
    for (const char* go : {"go infinite", "go ponder"}) {
        UCI uci;
        std::ostringstream out;
        uci.processCommand(go, out);
        EXPECT_EQ(countOf(out.str(), "bestmove "), 1) << go;
    }
}

TEST(UCITest, StopAndPonderhitWithoutASearchAreIgnored) {
    Gui gui;
    gui.send("stop");
    gui.send("ponderhit");
    gui.send("isready");
    ASSERT_TRUE(gui.waitFor("readyok"));
    EXPECT_EQ(gui.output.text(), "readyok\n");
}

TEST(UCITest, TheEndOfTheInputStopsOnlyWhatWouldNotEnd) {
    const auto run = [](const std::string& commands) {
        UCI uci;
        std::istringstream in(commands);
        std::ostringstream out;
        uci.loop(in, out);
        return out.str();
    };
    for (const char* end : {"", "quit\n"}) {
        // A limit of its own is kept
        EXPECT_TRUE(has(run(std::string("go depth 6\n") + end), "info depth 6 "));
        for (const char* go : {"go infinite\n", "go ponder wtime 1000 btime 1000\n"}) {
            EXPECT_EQ(countOf(run(std::string(go) + end), "bestmove "), 1) << go << end;
        }
    }
    // 'quit' does not wait out a long clock
    const auto start = std::chrono::steady_clock::now();
    EXPECT_TRUE(has(run("go wtime 36000000 btime 36000000\nquit\n"), "bestmove "));
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(60));
}

// -----------------------------------------------------------------------------
// Several threads
// -----------------------------------------------------------------------------
TEST(UCITest, ThreadsOptionIsAnnouncedAndClamped) {
    UCI uci;
    std::ostringstream out;
    uci.processCommand("uci", out);
    EXPECT_TRUE(has(out.str(), "option name Threads type spin default 1 min 1 max 64"));
    EXPECT_EQ(uci.threads(), 1);

    uci.processCommand("setoption name Threads value 4");
    EXPECT_EQ(uci.threads(), 4);
    uci.processCommand("setoption name Threads value four");  // Ignored
    EXPECT_EQ(uci.threads(), 4);
    uci.processCommand("setoption name threads value 1000");
    EXPECT_EQ(uci.threads(), 64);
    uci.processCommand("setoption name Threads value 0");
    EXPECT_EQ(uci.threads(), 1);
}

TEST(UCITest, FourThreadsEndOnEveryKindOfLimit) {
    Gui gui;
    gui.send("setoption name Threads value 4");
    gui.send("position startpos moves e2e4 e7e5");
    int count = 0;
    for (const char* go :
         {"go depth 8", "go nodes 20000", "go movetime 100", "go wtime 1000 btime 1000",
          "go wtime 0 btime 0"}) {
        gui.send(go);
        ASSERT_TRUE(gui.waitFor("bestmove ", ++count)) << go;
        const std::string out = gui.output.text();
        EXPECT_FALSE(gui.uci.parseMove(lastBestMove(out)).isNull()) << go << out;
    }
    // Earlier searches may have reported this depth as well: wait for one more line
    const int before = countOf(gui.output.text(), "info depth 8 ");
    gui.send("go infinite");
    ASSERT_TRUE(gui.waitFor("info depth 8 ", before + 1));
    gui.send("stop");
    ASSERT_TRUE(gui.waitFor("bestmove ", ++count));
    const std::string out = gui.output.text();
    EXPECT_FALSE(gui.uci.parseMove(lastBestMove(out)).isNull()) << out;
}

// The first thread stops at its limit, so whatever lies above it was searched by helpers,
// each of which counts at least the node it was stopped at
TEST(UCITest, HelpersSearchUnlessTheSearchEndsAtOnce) {
    const auto nodesOf = [](const char* threads, const char* go) {
        UCI uci;
        std::ostringstream out;
        uci.processCommand(std::string("setoption name Threads value ") + threads);
        uci.processCommand(go, out);
        std::istringstream line(out.str().substr(out.str().rfind(" nodes ") + 7));
        long long nodes = 0;
        line >> nodes;
        return nodes;
    };
    EXPECT_EQ(nodesOf("1", "go nodes 20000"), 20'000);
    EXPECT_GE(nodesOf("4", "go nodes 20000"), 20'003);

    // Nothing is left for them to do here
    EXPECT_EQ(nodesOf("4", "go depth 1"), nodesOf("1", "go depth 1"));
    EXPECT_EQ(nodesOf("4", "go wtime 0 btime 0"), nodesOf("1", "go wtime 0 btime 0"));
}

TEST(UCITest, FourThreadsFindMates) {
    UCI uci;
    uci.processCommand("setoption name Threads value 4");
    std::ostringstream one;
    uci.processCommand("position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    uci.processCommand("go depth 4", one);
    EXPECT_TRUE(has(one.str(), " score mate 1 ")) << one.str();
    EXPECT_TRUE(has(one.str(), "bestmove a1a8")) << one.str();

    std::ostringstream two;
    uci.processCommand("position fen 7k/8/8/8/8/8/R7/1R4K1 w - - 0 1");
    uci.processCommand("go depth 6", two);
    EXPECT_TRUE(has(two.str(), " score mate 2 ")) << two.str();
}

TEST(UCITest, ThreadsCanChangeBetweenAndDuringSearches) {
    Gui gui;
    gui.send("position startpos");
    int count = 0;
    for (const char* threads : {"4", "2", "1", "3"}) {
        // The running search is stopped before the helpers are changed
        gui.send("go infinite");
        gui.send(std::string("setoption name Threads value ") + threads);
        ASSERT_TRUE(gui.waitFor("bestmove ", ++count)) << threads;
        gui.send("go depth 5");
        ASSERT_TRUE(gui.waitFor("bestmove ", ++count)) << threads;
    }
    gui.send("ucinewgame");
    gui.send("go depth 5");
    ASSERT_TRUE(gui.waitFor("bestmove ", ++count));
    EXPECT_FALSE(has(gui.output.text(), "bestmove 0000"));
}

// Back at one thread, after ucinewgame, the engine is the one it was
TEST(UCITest, OneThreadAfterSeveralSearchesAsBefore) {
    const auto lastNodes = [](const std::string& text) {
        std::istringstream line(text.substr(text.rfind(" nodes ") + 7));
        long long nodes = 0;
        line >> nodes;
        return nodes;
    };
    UCI fresh;
    std::ostringstream expected;
    fresh.processCommand("go depth 7", expected);

    UCI used;
    std::ostringstream ignored;
    used.processCommand("setoption name Threads value 4");
    used.processCommand("go depth 7", ignored);
    used.processCommand("setoption name Threads value 1");
    used.processCommand("ucinewgame");
    std::ostringstream out;
    used.processCommand("go depth 7", out);
    EXPECT_EQ(lastNodes(out.str()), lastNodes(expected.str()));
    EXPECT_EQ(lastBestMove(out.str()), lastBestMove(expected.str()));
}


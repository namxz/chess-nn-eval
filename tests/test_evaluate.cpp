#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bench.hpp"
#include "evaluate.hpp"
#include "movegen.hpp"
#include "search.hpp"

namespace {

Board fromFen(const std::string& fen) {
    Board board;
    EXPECT_TRUE(board.setFen(fen)) << fen;
    return board;
}

// The same position seen by the other colour: ranks reversed, colours and turn swapped
std::string mirrored(const std::string& fen) {
    std::istringstream in(fen);
    std::string placement, side, castling, ep;
    in >> placement >> side >> castling >> ep;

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
        flipped = flipped.empty() ? swapCase(rank) : swapCase(rank) + "/" + flipped;
    }
    if (ep != "-") ep[1] = static_cast<char>('1' + '8' - ep[1]);
    return flipped + (side == "w" ? " b " : " w ") +
           (castling == "-" ? castling : swapCase(castling)) + " " + ep;
}

// The benchmark positions and those of random games from each of them
std::vector<Board> samplePositions() {
    std::vector<Board> boards;
    std::mt19937 random(1);
    for (const char* fen : kBenchPositions) {
        for (int game = 0; game < 8; ++game) {
            Board board = fromFen(fen);
            for (int ply = 0; ply < 80; ++ply) {
                boards.push_back(board);
                MoveList moves;
                generateLegalMoves(board, moves);
                if (moves.empty()) break;
                board.makeMove(moves[random() % moves.size()]);
            }
        }
    }
    return boards;
}

// White's coefficient minus Black's for one parameter
int coeff(const std::string& fen, int param) {
    return Eval::trace(fromFen(fen)).coeff[static_cast<size_t>(param)];
}

int score(const std::string& fen) { return Eval::evaluate(fromFen(fen)); }

}  // namespace

TEST(EvaluateTest, MirroredPositionsScoreTheSame) {
    const std::vector<Board> boards = samplePositions();
    ASSERT_GT(boards.size(), 5000u);
    for (const Board& board : boards) {
        const std::string fen = board.toFen();
        ASSERT_EQ(Eval::evaluate(board), score(mirrored(fen))) << fen;
    }
}

TEST(EvaluateTest, TraceTimesWeightsIsTheEvaluation) {
    for (const Board& board : samplePositions()) {
        const Eval::Trace trace = Eval::trace(board);
        int mg = 0;
        int eg = 0;
        for (int p = 0; p < Eval::kParamCount; ++p) {
            mg += Eval::middlegameWeight(p) * trace.coeff[static_cast<size_t>(p)];
            eg += Eval::endgameWeight(p) * trace.coeff[static_cast<size_t>(p)];
        }
        int white = (mg * trace.phase + eg * (Eval::kMaxPhase - trace.phase)) / Eval::kMaxPhase;
        if ((white > 0 && trace.drawish[0]) || (white < 0 && trace.drawish[1])) {
            white /= Eval::kDrawishDivisor;
        }
        const int expected = board.sideToMove() == Colour::WHITE ? white : -white;
        ASSERT_EQ(Eval::evaluate(board), expected) << board.toFen();
    }
}

TEST(EvaluateTest, PhaseFollowsThePiecesLeft) {
    EXPECT_EQ(Eval::trace(fromFen(STARTING_FEN)).phase, Eval::kMaxPhase);
    EXPECT_EQ(Eval::trace(fromFen("4k3/pppp4/8/8/8/8/4PPPP/4K3 w - - 0 1")).phase, 0);
    EXPECT_EQ(Eval::trace(fromFen("4k3/8/8/8/8/8/8/1N2K2R w - - 0 1")).phase, 3);
    // Three extra queens
    EXPECT_EQ(Eval::trace(fromFen("rnbqkbnr/8/8/8/8/8/QQQ5/RNBQKBNR w - - 0 1")).phase,
              Eval::kMaxPhase);
}

TEST(EvaluateTest, CountsDoubledIsolatedAndPassedPawns) {
    // e2 and e3 doubled, both isolated; only the front one counts as passed (third rank)
    const std::string doubled = "4k3/8/8/8/8/4P3/4P3/4K3 w - - 0 1";
    EXPECT_EQ(coeff(doubled, Eval::kDoubled), 1);
    EXPECT_EQ(coeff(doubled, Eval::kIsolated), 2);
    EXPECT_EQ(coeff(doubled, Eval::kPassed + 2), 1);
    EXPECT_EQ(coeff(doubled, Eval::kPassed + 1), 0);

    // d7 and e5 stop each other
    const std::string stopped = "4k3/3p4/8/4P3/8/8/8/4K3 w - - 0 1";
    for (int rank = 0; rank < 8; ++rank) EXPECT_EQ(coeff(stopped, Eval::kPassed + rank), 0);

    // b6 is White's sixth rank, g4 is Black's fifth
    const std::string passers = "4k3/8/1P6/8/6p1/8/8/4K3 w - - 0 1";
    EXPECT_EQ(coeff(passers, Eval::kPassed + 5), 1);
    EXPECT_EQ(coeff(passers, Eval::kPassed + 4), -1);

    // a2 and b2 support each other; the h-pawn has no neighbour
    EXPECT_EQ(coeff("4k3/8/8/8/8/8/PP5P/4K3 w - - 0 1", Eval::kIsolated), 1);
}

TEST(EvaluateTest, CountsTheBishopPair) {
    EXPECT_EQ(coeff("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1", Eval::kBishopPair), 1);
    EXPECT_EQ(coeff("2b1kb2/8/8/8/8/8/8/4KB2 w - - 0 1", Eval::kBishopPair), -1);
}

TEST(EvaluateTest, TellsOpenFromHalfOpenFiles) {
    const std::string open = "4k3/8/8/8/8/8/1P6/R3K3 w - - 0 1";
    EXPECT_EQ(coeff(open, Eval::kRookOpen), 1);
    EXPECT_EQ(coeff(open, Eval::kRookHalfOpen), 0);

    const std::string halfOpen = "4k3/p7/8/8/8/8/1P6/R3K3 w - - 0 1";
    EXPECT_EQ(coeff(halfOpen, Eval::kRookOpen), 0);
    EXPECT_EQ(coeff(halfOpen, Eval::kRookHalfOpen), 1);

    const std::string closed = "4k3/8/8/8/8/8/P7/R3K3 w - - 0 1";
    EXPECT_EQ(coeff(closed, Eval::kRookOpen) + coeff(closed, Eval::kRookHalfOpen), 0);
}

TEST(EvaluateTest, MobilityLeavesOutOwnPiecesAndSquaresPawnsAttack) {
    // The knight on c3 reaches eight squares; the pawn on e6 guards d5
    EXPECT_EQ(coeff("4k3/8/8/8/8/2N5/8/4K3 w - - 0 1", Eval::kKnightMob + 8), 1);
    EXPECT_EQ(coeff("4k3/8/4p3/8/8/2N5/8/4K3 w - - 0 1", Eval::kKnightMob + 7), 1);
    EXPECT_EQ(coeff("4k3/8/4p3/8/8/2N5/4P3/4K3 w - - 0 1", Eval::kKnightMob + 6), 1);
}

TEST(EvaluateTest, CountsTheShieldOfACastledKing) {
    const std::string castled = "4k3/8/8/8/8/7P/5PP1/6K1 w - - 0 1";
    EXPECT_EQ(coeff(castled, Eval::kShieldNear), 2);
    EXPECT_EQ(coeff(castled, Eval::kShieldFar), 1);

    const std::string black = "6k1/5pp1/7p/8/8/8/8/4K3 w - - 0 1";
    EXPECT_EQ(coeff(black, Eval::kShieldNear), -2);
    EXPECT_EQ(coeff(black, Eval::kShieldFar), -1);

    EXPECT_EQ(coeff("4k3/8/8/8/8/8/3PPP2/4K3 w - - 0 1", Eval::kShieldNear), 0);
}

TEST(EvaluateTest, CountsFilesWithoutPawnsAtTheKing) {
    // The king on h1 has two files; the pawn on g2 closes one. Black's are all closed
    const std::string open = "4k3/3ppp2/8/8/8/8/6P1/7K w - - 0 1";
    EXPECT_EQ(coeff(open, Eval::kKingOpen), 1);
    EXPECT_EQ(coeff(open, Eval::kKingHalfOpen), 0);

    // Next to the king counts as much as on its own file
    EXPECT_EQ(coeff("4k3/3ppp2/8/8/8/8/5PP1/6K1 w - - 0 1", Eval::kKingOpen), 1);

    const std::string halfOpen = "4k3/3ppp1p/8/8/8/8/6P1/7K w - - 0 1";
    EXPECT_EQ(coeff(halfOpen, Eval::kKingOpen), 0);
    EXPECT_EQ(coeff(halfOpen, Eval::kKingHalfOpen), 1);
}

TEST(EvaluateTest, KingDangerNeedsTwoAttackers) {
    // The zone of the king on g8 is f6 to h8. The knight on e5 attacks f7 and g6
    const std::string alone = "6k1/8/8/4N3/8/8/8/K7 w - - 0 1";
    for (int units = 0; units < Eval::kKingDangerSize; ++units) {
        EXPECT_EQ(coeff(alone, Eval::kKingDanger + units), 0) << units;
    }
    // With a bishop on g6 and h7, a rook on f6 to f8, a queen on f7, g6 and h6 to h8
    EXPECT_EQ(coeff("6k1/8/8/4N3/8/3B4/8/K7 w - - 0 1", Eval::kKingDanger + 2 * 2 + 2 * 2), 1);
    EXPECT_EQ(coeff("6k1/8/8/4N3/8/8/8/K4R2 w - - 0 1", Eval::kKingDanger + 2 * 2 + 3 * 3), 1);
    EXPECT_EQ(coeff("6k1/8/8/4N2Q/8/8/8/K7 w - - 0 1", Eval::kKingDanger + 2 * 2 + 5 * 5), 1);
}

TEST(EvaluateTest, KingBelongsInTheCentreOfAPawnEnding) {
    EXPECT_GT(score("7k/pp6/8/8/4K3/8/PP6/8 w - - 0 1"),
              score("7k/pp6/8/8/8/8/PP6/7K w - - 0 1"));
}

TEST(EvaluateTest, KingBelongsInTheCornerOfAMiddlegame) {
    EXPECT_GT(score("rnbq1rk1/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1RK1 w - - 0 1"),
              score("rnbq1rk1/pppppppp/8/8/4K3/8/PPPPPPPP/RNBQ1R2 w - - 0 1"));
}

TEST(EvaluateTest, ScalesDownASideThatCanHardlyWin) {
    EXPECT_LT(score("4k3/4b3/8/8/8/8/8/R3K3 w - - 0 1"), 100);    // Rook against bishop
    EXPECT_GT(score("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"), 300);      // A whole rook
    EXPECT_GT(score("4k3/8/8/8/8/8/8/1NB1K3 w - - 0 1"), 300);    // Bishop and knight
}

TEST(EvaluateTest, StartPositionIsAboutLevel) {
    EXPECT_GE(score(STARTING_FEN), 0);
    EXPECT_LT(score(STARTING_FEN), 80);
}

// -----------------------------------------------------------------------------
// A bare king
// -----------------------------------------------------------------------------
std::optional<int> bareKing(const char* fen) { return Eval::bareKingScore(fromFen(fen)); }

TEST(BareKingTest, OnlyScoresAKingAloneThatPiecesCanMate) {
    EXPECT_FALSE(bareKing(STARTING_FEN));
    EXPECT_FALSE(bareKing("4k3/7p/8/8/8/8/8/2BNK3 w - - 0 1"));
    EXPECT_FALSE(bareKing("4k3/8/8/8/8/8/4P3/2B1K3 w - - 0 1"));  // The pawn has to promote

    // Two knights, a single minor piece or bishops on one colour cannot force mate
    for (const char* fen : {"4k3/8/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/2B1K3 w - - 0 1",
                            "4k3/8/8/8/8/8/8/1N2K3 b - - 0 1", "4k3/8/8/8/8/8/8/1N2K1N1 w - - 0 1",
                            "4k3/8/8/8/8/8/8/B1B1K3 w - - 0 1"}) {
        EXPECT_EQ(bareKing(fen), 0) << fen;
    }
    // The other side to move, then the colours swapped
    const int won = bareKing("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").value_or(0);
    EXPECT_GT(won, 1000);
    EXPECT_EQ(bareKing("4k3/8/8/8/8/8/8/R3K3 b - - 0 1"), -won);
    EXPECT_EQ(bareKing("r3k3/8/8/8/8/8/8/4K3 b - - 0 1"), won);
}

TEST(BareKingTest, MoreMaterialIsNeverWorthLess) {
    // The king in the best corner for bishop and knight, then in the centre for the others
    const auto minor = bareKing("7k/8/6K1/8/8/8/8/1NB5 w - - 0 1");
    EXPECT_GT(bareKing("8/8/8/3k4/8/8/8/KQB5 w - - 0 1"), minor);
    EXPECT_GT(bareKing("7k/8/6K1/8/8/8/4P3/1NB5 w - - 0 1"), minor);
    EXPECT_GT(bareKing("8/8/8/3k4/8/8/8/KQ6 w - - 0 1"), bareKing("8/8/8/3k4/8/8/8/KR6 w - - 0 1"));
}

TEST(BareKingTest, DrivesTheKingWhereItCanBeMated) {
    // With a rook any edge will do
    EXPECT_GT(bareKing("k7/8/8/8/3K4/8/8/7R w - - 0 1"),
              bareKing("8/8/8/8/3K4/8/3k4/7R w - - 0 1"));
    // The bishop on c1 attacks a1 and h8, the one on f1 the other two corners
    EXPECT_GT(bareKing("7k/8/8/3K4/8/8/8/1NB5 w - - 0 1"),
              bareKing("k7/8/8/3K4/8/8/8/1NB5 w - - 0 1"));
    EXPECT_GT(bareKing("k7/8/8/3K4/8/8/8/1N3B2 w - - 0 1"),
              bareKing("7k/8/8/3K4/8/8/8/1N3B2 w - - 0 1"));
}

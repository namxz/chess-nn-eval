#include <gtest/gtest.h>

#include <algorithm>
#include <random>

#include "bench.hpp"
#include "board.hpp"
#include "movegen.hpp"
#include "see.hpp"

// -----------------------------------------------------------------------------
// Exchanges worked out by hand: P 100, N 320, B 330, R 500, Q 900
// -----------------------------------------------------------------------------
TEST(SeeTest, HandCheckedExchanges) {
    using S = Square;
    using F = MoveFlag;
    struct Case {
        const char* name;
        const char* fen;
        Move move;
        int value;
    };
    const Case cases[] = {
        {"undefended pawn", "4k3/8/8/3p4/8/8/8/3RK3 w - - 0 1",
         Move(S::SQ_D1, S::SQ_D5, F::CAPTURE), 100},
        {"rook for a defended pawn", "4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1",
         Move(S::SQ_D1, S::SQ_D5, F::CAPTURE), -400},
        {"pawn takes a defended knight", "4k3/8/2p5/3n4/4P3/8/8/4K3 w - - 0 1",
         Move(S::SQ_E4, S::SQ_D5, F::CAPTURE), 220},
        {"x-ray behind the capturer", "3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1",
         Move(S::SQ_D2, S::SQ_D5, F::CAPTURE), 100},
        {"x-ray behind the defender", "3rk3/3r4/8/3p4/8/8/3R4/4K3 w - - 0 1",
         Move(S::SQ_D2, S::SQ_D5, F::CAPTURE), -400},
        {"queen behind a bishop", "4k3/8/2p5/3p4/8/1B6/Q7/4K3 w - - 0 1",
         Move(S::SQ_B3, S::SQ_D5, F::CAPTURE), -130},
        {"known: rook takes a free pawn", "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1",
         Move(S::SQ_E1, S::SQ_E5, F::CAPTURE), 100},
        {"known: knight takes a defended pawn",
         "1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1",
         Move(S::SQ_D3, S::SQ_E5, F::CAPTURE), -220},
        {"en passant", "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
         Move(S::SQ_E5, S::SQ_D6, F::EN_PASSANT), 100},
        {"en passant, recaptured", "4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1",
         Move(S::SQ_E5, S::SQ_D6, F::EN_PASSANT), 0},
        {"en passant opens a file", "3rk3/8/8/3pP3/8/8/8/3RK3 w - d6 0 1",
         Move(S::SQ_E5, S::SQ_D6, F::EN_PASSANT), 100},
        {"promotion", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
         Move(S::SQ_A7, S::SQ_A8, F::PROMOTION_QUEEN), 800},
        {"promotion, recaptured", "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
         Move(S::SQ_A7, S::SQ_A8, F::PROMOTION_QUEEN), -100},
        {"underpromotion", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
         Move(S::SQ_A7, S::SQ_A8, F::PROMOTION_KNIGHT), 220},
        {"capture and promotion", "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
         Move(S::SQ_A7, S::SQ_B8, F::PROMOTION_QUEEN_CAPTURE), 1300},
        {"capture and promotion, recaptured", "1r1rk3/P7/8/8/8/8/8/4K3 w - - 0 1",
         Move(S::SQ_A7, S::SQ_B8, F::PROMOTION_QUEEN_CAPTURE), 400},
        {"recapturing pawn promotes", "4k3/P7/2n5/8/8/8/8/4K3 b - - 0 1",
         Move(S::SQ_C6, S::SQ_B8), -1120},
        {"king takes an undefended pawn", "4k3/8/8/8/8/8/3p4/4K3 w - - 0 1",
         Move(S::SQ_E1, S::SQ_D2, F::CAPTURE), 100},
        {"king cannot recapture a backed-up rook", "3k4/3p4/8/8/8/8/3R4/3RK3 w - - 0 1",
         Move(S::SQ_D2, S::SQ_D7, F::CAPTURE), 100},
        {"king recaptures", "3k4/3p4/8/8/8/8/3R4/4K3 w - - 0 1",
         Move(S::SQ_D2, S::SQ_D7, F::CAPTURE), -400},
        {"quiet move to an attacked square", "4k3/8/4p3/8/8/2N5/8/4K3 w - - 0 1",
         Move(S::SQ_C3, S::SQ_D5), -320},
        {"castling", "4k3/8/8/8/8/8/8/4K2R w K - 0 1", Move(S::SQ_E1, S::SQ_G1, F::KING_CASTLE), 0},
    };
    for (const Case& c : cases) {
        Board board;
        ASSERT_TRUE(board.setFen(c.fen)) << c.name;
        EXPECT_TRUE(see(board, c.move, c.value)) << c.name;
        EXPECT_FALSE(see(board, c.move, c.value + 1)) << c.name;
    }
}

// -----------------------------------------------------------------------------
// Against an exchange actually played out on a board, over random positions
// -----------------------------------------------------------------------------
namespace {

int referenceValue(PieceType pt) {
    constexpr int values[] = {100, 320, 330, 500, 900, 20000};
    return values[static_cast<int>(pt)];
}

int materialTaken(const Board& board, Move m) {
    int taken = 0;
    if (m.flag() == MoveFlag::EN_PASSANT) {
        taken = referenceValue(PieceType::PAWN);
    } else if (m.isCapture()) {
        taken = referenceValue(typeOf(board.pieceAt(m.to())));
    }
    if (m.isPromotion()) {
        taken += referenceValue(m.promotionPieceType()) - referenceValue(PieceType::PAWN);
    }
    return taken;
}

// The most the side to move can win by capturing on 'to', least valuable piece first
int exchangeOn(const Board& board, Square to) {
    MoveList moves;
    generatePseudoLegalMoves(board, moves);
    Move best;
    int bestValue = 1'000'000;
    for (const Move& m : moves) {
        if (m.to() != to || !m.isCapture()) continue;
        if (m.isPromotion() && m.promotionPieceType() != PieceType::QUEEN) continue;
        const int value = referenceValue(typeOf(board.pieceAt(m.from())));
        // Among equals the lowest square, as see() takes them
        if (value < bestValue || (value == bestValue && m.from() < best.from())) {
            best = m;
            bestValue = value;
        }
    }
    if (best.isNull()) return 0;

    Board next = board;
    next.makeMove(best);
    if (bestValue == referenceValue(PieceType::KING) &&
        isSquareAttacked(next, to, next.sideToMove())) {
        return 0;
    }
    return std::max(0, materialTaken(board, best) - exchangeOn(next, to));
}

}  // namespace

TEST(SeeTest, AgreesWithPlayingTheExchangeOut) {
    std::mt19937 random(1);  // The same sequence on every platform
    int checked = 0;
    for (const char* fen : kBenchPositions) {
        for (int game = 0; game < 20; ++game) {
            Board board;
            ASSERT_TRUE(board.setFen(fen)) << fen;
            for (int ply = 0; ply < 20; ++ply) {
                MoveList moves;
                generateLegalMoves(board, moves);
                if (moves.empty()) break;

                for (const Move& m : moves) {
                    if (m.flag() == MoveFlag::KING_CASTLE || m.flag() == MoveFlag::QUEEN_CASTLE) {
                        continue;
                    }
                    Board after = board;
                    after.makeMove(m);
                    const int value = materialTaken(board, m) - exchangeOn(after, m.to());
                    ASSERT_TRUE(see(board, m, value)) << board.toFen() << " move " << m.raw();
                    ASSERT_FALSE(see(board, m, value + 1)) << board.toFen() << " move " << m.raw();
                    ++checked;
                }
                board.makeMove(moves[random() % moves.size()]);
            }
        }
    }
    EXPECT_GT(checked, 50'000);
}

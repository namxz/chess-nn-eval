#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "datagen.hpp"
#include "movegen.hpp"

namespace {

using datagen::Record;

Board boardFrom(const std::string& fen) {
    Board board;
    EXPECT_TRUE(board.setFen(fen)) << fen;
    return board;
}

Move moveBetween(const Board& board, Square from, Square to) {
    MoveList moves;
    generateLegalMoves(board, moves);
    for (Move m : moves) {
        if (m.from() == from && m.to() == to) return m;
    }
    ADD_FAILURE() << "no such move";
    return Move{};
}

Board boardOf(const datagen::Position& position) {
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        for (int file = 0; file < 8; ++file) {
            const Piece piece = position.squares[static_cast<size_t>(rank * 8 + file)];
            fen += piece == Piece::NONE ? '1' : "PNBRQKpnbrqk"[static_cast<size_t>(piece)];
        }
        if (rank > 0) fen += '/';
    }
    return boardFrom(fen + (position.sideToMove == Colour::WHITE ? " w - -" : " b - -"));
}

std::vector<Record> playSeeds(datagen::Player& player, uint64_t seed) {
    std::vector<Record> records;
    for (uint64_t number = 0; number < 6; ++number) {
        if (const auto game = player.play(datagen::gameSeed(seed, 0, number))) {
            records.insert(records.end(), game->records.begin(), game->records.end());
        }
    }
    return records;
}

}  // namespace

TEST(DatagenTest, RecordDecodesToTheSamePosition) {
    const char* fens[] = {
        STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 7 30",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 99 80",
        "7k/8/8/8/8/8/8/K7 b - - 0 1",
        "QQQQkQQQ/8/8/8/8/8/8/4K3 b - - 300 200",
    };
    for (const char* fen : fens) {
        const Board board = boardFrom(fen);
        std::vector<Record> records{datagen::encode(board, -1234)};
        datagen::setResult(records, datagen::kDraw);
        const datagen::Position position = datagen::decode(records[0]);
        for (int s = 0; s < 64; ++s) {
            EXPECT_EQ(position.squares[static_cast<size_t>(s)],
                      board.pieceAt(static_cast<Square>(s)))
                << fen << " square " << s;
        }
        EXPECT_EQ(position.sideToMove, board.sideToMove()) << fen;
        EXPECT_EQ(position.halfmoveClock, std::min(board.halfmoveClock(), 255)) << fen;
        EXPECT_EQ(position.score, -1234);
        EXPECT_EQ(position.result, 1);
    }
}

TEST(DatagenTest, RecordLayoutIsFixed) {
    const Record record = datagen::encode(boardFrom("7k/8/8/8/8/8/8/K7 b - - 3 9"), -2);
    Record expected{};
    expected[0] = 0x01;   // a1
    expected[7] = 0x80;   // h8
    expected[8] = 0xB5;   // White king in the low nibble, black king in the high one
    expected[24] = 0xFE;
    expected[25] = 0xFF;
    expected[27] = 1;
    expected[28] = 3;
    EXPECT_EQ(record, expected);
}

TEST(DatagenTest, ResultIsSeenFromTheSideToMove) {
    std::vector<Record> records{
        datagen::encode(boardFrom("7k/8/8/8/8/8/8/K7 w - - 0 1"), 0),
        datagen::encode(boardFrom("7k/8/8/8/8/8/8/K7 b - - 0 1"), 0)};
    datagen::setResult(records, datagen::kWhiteWins);
    EXPECT_EQ(datagen::decode(records[0]).result, 2);
    EXPECT_EQ(datagen::decode(records[1]).result, 0);
    datagen::setResult(records, datagen::kBlackWins);
    EXPECT_EQ(datagen::decode(records[0]).result, 0);
    EXPECT_EQ(datagen::decode(records[1]).result, 2);
}

TEST(DatagenTest, WonGamesGiveSignedScoresAndResultsForBothSides) {
    // One side is without its queen and rooks
    const char* fens[] = {"1nb1kbn1/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1",
                          "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NB1KBN1 w kq - 0 1"};
    datagen::Player player(nullptr, 2000);
    for (int i = 0; i < 2; ++i) {
        const Board board = boardFrom(fens[i]);
        const int winner = i == 0 ? datagen::kWhiteWins : datagen::kBlackWins;
        const auto game = player.playFrom(board, {board.key()}, Score::INF);
        ASSERT_TRUE(game);
        EXPECT_EQ(game->whiteResult, winner);
        EXPECT_LT(game->plies, 20);  // Given up as lost, long before the mate
        bool sawWinner = false;
        bool sawLoser = false;
        for (const Record& record : game->records) {
            const datagen::Position position = datagen::decode(record);
            const bool winning = (position.sideToMove == Colour::WHITE) == (i == 0);
            EXPECT_EQ(position.result, winning ? 2 : 0);
            EXPECT_EQ(position.score > 0, winning) << position.score;
            (winning ? sawWinner : sawLoser) = true;
        }
        EXPECT_TRUE(sawWinner && sawLoser);
    }
}

TEST(DatagenTest, DiscardsOpeningsThatAreAlreadyDecided) {
    const Board board = boardFrom("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    datagen::Player player(nullptr, 300);
    EXPECT_FALSE(player.playFrom(board, {board.key()}, 400));
}

TEST(DatagenTest, PlayedGamesKeepOnlyQuietPositions) {
    datagen::Player player(nullptr, 300);
    const std::vector<Record> records = playSeeds(player, 3);
    ASSERT_GT(records.size(), 100u);
    for (const Record& record : records) {
        const datagen::Position position = datagen::decode(record);
        const Board board = boardOf(position);
        EXPECT_FALSE(isInCheck(board, board.sideToMove())) << board.toFen();
        EXPECT_LT(std::abs(position.score), 3000) << board.toFen();
    }
}

TEST(DatagenTest, SameSeedGivesTheSameBytes) {
    datagen::Player player(nullptr, 300);
    datagen::Player other(nullptr, 300);
    const std::vector<Record> records = playSeeds(player, 1);
    ASSERT_FALSE(records.empty());
    EXPECT_EQ(playSeeds(other, 1), records);
    EXPECT_EQ(playSeeds(player, 1), records);  // Nothing is left over from before
    EXPECT_NE(playSeeds(player, 2), records);
    EXPECT_NE(datagen::gameSeed(1, 0, 1), datagen::gameSeed(1, 1, 0));
}

TEST(DatagenTest, FiltersChecksCapturesAndMateScores) {
    const Board quiet = boardFrom("4k3/1P6/8/3p4/4P3/8/8/4K3 w - - 0 1");
    const Move push = moveBetween(quiet, Square::SQ_E4, Square::SQ_E5);
    EXPECT_TRUE(datagen::keepPosition(quiet, push, 2999));
    EXPECT_TRUE(datagen::keepPosition(quiet, push, -2999));
    EXPECT_FALSE(datagen::keepPosition(quiet, push, 3000));
    EXPECT_FALSE(datagen::keepPosition(quiet, push, -Score::matedIn(4)));
    EXPECT_FALSE(
        datagen::keepPosition(quiet, moveBetween(quiet, Square::SQ_E4, Square::SQ_D5), 0));
    EXPECT_FALSE(
        datagen::keepPosition(quiet, moveBetween(quiet, Square::SQ_B7, Square::SQ_B8), 0));

    const Board check = boardFrom("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
    EXPECT_FALSE(datagen::keepPosition(check, Move(Square::SQ_E1, Square::SQ_D1), 0));
}

TEST(DatagenTest, RulesEndTheGame) {
    const auto result = [](const char* fen) {
        const Board board = boardFrom(fen);
        return datagen::ruleResult(board, {board.key()});
    };
    EXPECT_EQ(result("R6k/8/7K/8/8/8/8/8 b - - 0 1"), datagen::kWhiteWins);
    EXPECT_EQ(result("r6K/8/7k/8/8/8/8/8 w - - 100 80"), datagen::kBlackWins);  // Mate first
    EXPECT_EQ(result("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), datagen::kDraw);
    EXPECT_EQ(result("7k/8/8/8/8/8/8/KN6 w - - 0 1"), datagen::kDraw);
    EXPECT_EQ(result("7k/8/8/8/8/8/P7/K7 w - - 100 80"), datagen::kDraw);
    EXPECT_FALSE(result(STARTING_FEN));

    const Board board;
    EXPECT_FALSE(datagen::ruleResult(board, {board.key(), 1, board.key()}));
    EXPECT_EQ(datagen::ruleResult(board, {board.key(), board.key(), board.key()}),
              datagen::kDraw);
}

TEST(DatagenTest, AdjudicatesLastingScores) {
    for (const int sign : {1, -1}) {
        datagen::Adjudicator adjudicator;
        for (int ply = 0; ply < 5; ++ply) EXPECT_FALSE(adjudicator.add(sign * 1500, ply));
        EXPECT_EQ(adjudicator.add(sign * 1500, 5),
                  sign > 0 ? datagen::kWhiteWins : datagen::kBlackWins);
    }

    datagen::Adjudicator interrupted;
    for (int ply = 0; ply < 5; ++ply) EXPECT_FALSE(interrupted.add(2000, ply));
    EXPECT_FALSE(interrupted.add(1499, 5));
    EXPECT_FALSE(interrupted.add(2000, 6));

    // Level scores count only after move 60
    datagen::Adjudicator level;
    for (int ply = 0; ply < 131; ++ply) EXPECT_FALSE(level.add(ply % 2 ? 8 : -8, ply)) << ply;
    EXPECT_EQ(level.add(0, 131), datagen::kDraw);

    datagen::Adjudicator restless;
    for (int ply = 120; ply < 131; ++ply) EXPECT_FALSE(restless.add(0, ply));
    EXPECT_FALSE(restless.add(9, 131));
    EXPECT_FALSE(restless.add(0, 132));

    datagen::Adjudicator tooLong;
    EXPECT_FALSE(tooLong.add(100, 399));
    EXPECT_EQ(tooLong.add(100, 400), datagen::kDraw);
}

TEST(DatagenTest, SoftNodeLimitStartsNoFurtherDepth) {
    TranspositionTable tt(1);
    Search search(tt);
    Board board;
    SearchLimits limits;
    limits.depth = 100;
    limits.softNodes = 3000;
    std::vector<long long> nodes;
    const SearchInfo info = search.think(board, limits, {},
                                         [&](const SearchInfo& i) { nodes.push_back(i.nodes); });
    ASSERT_GE(nodes.size(), 2u);
    EXPECT_GE(info.nodes, 3000);
    EXPECT_LT(nodes[nodes.size() - 2], 3000);
}

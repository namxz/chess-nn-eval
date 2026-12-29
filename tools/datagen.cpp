#include "datagen.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>

#include "movegen.hpp"

namespace datagen {
namespace {

constexpr int kRandomPlies = 8;  // Or one more, so that either side may move first
constexpr int kMaxOpeningScore = 400;
constexpr int kMaxRecordScore = 3000;
constexpr int kWinScore = 1500;
constexpr int kWinPlies = 6;
constexpr int kDrawScore = 8;
constexpr int kDrawPlies = 12;
constexpr int kDrawAfterMove = 60;
constexpr int kMaxGamePlies = 400;
constexpr int kMaxDepth = 100;       // The node limits end a search long before
constexpr int kHardNodeFactor = 4;

uint64_t splitMix(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

}  // namespace

Record encode(const Board& board, int score) {
    Record record{};
    Bitboard occupied = board.occupied();
    for (size_t i = 0; i < 8; ++i) record[i] = static_cast<uint8_t>(occupied >> (8 * i));
    for (size_t i = 0; occupied; ++i) {
        const auto code = static_cast<uint8_t>(board.pieceAt(popLsb(occupied)));
        record[8 + i / 2] |= static_cast<uint8_t>(code << (4 * (i % 2)));
    }
    const auto bits = static_cast<uint16_t>(score);
    record[24] = static_cast<uint8_t>(bits);
    record[25] = static_cast<uint8_t>(bits >> 8);
    record[27] = static_cast<uint8_t>(board.sideToMove());
    record[28] = static_cast<uint8_t>(std::min(board.halfmoveClock(), 255));
    return record;
}

Position decode(const Record& record) {
    Position position{};
    position.squares.fill(Piece::NONE);
    Bitboard occupied = 0;
    for (size_t i = 0; i < 8; ++i) occupied |= Bitboard{record[i]} << (8 * i);
    for (size_t i = 0; occupied; ++i) {
        const int code = record[8 + i / 2] >> (4 * (i % 2)) & 0xF;
        position.squares[static_cast<size_t>(popLsb(occupied))] = static_cast<Piece>(code);
    }
    position.score = static_cast<int16_t>(record[24] | record[25] << 8);
    position.result = record[26];
    position.sideToMove = static_cast<Colour>(record[27]);
    position.halfmoveClock = record[28];
    return position;
}

void setResult(std::vector<Record>& records, int whiteResult) {
    for (Record& record : records) {
        const bool white = record[27] == 0;
        record[26] = static_cast<uint8_t>(white ? whiteResult : kWhiteWins - whiteResult);
    }
}

bool keepPosition(const Board& board, Move best, int score) {
    return !best.isCapture() && !best.isPromotion() && std::abs(score) < kMaxRecordScore &&
           !isInCheck(board, board.sideToMove());
}

std::optional<int> ruleResult(const Board& board, const std::vector<Key>& history) {
    MoveList moves;
    generateLegalMoves(board, moves);
    // Mate and stalemate end the game before any draw can be claimed
    if (moves.empty()) {
        if (!isInCheck(board, board.sideToMove())) return kDraw;
        return board.sideToMove() == Colour::WHITE ? kBlackWins : kWhiteWins;
    }
    if (board.isDeadPosition() || board.halfmoveClock() >= 100 ||
        std::count(history.begin(), history.end(), board.key()) >= 3) {
        return kDraw;
    }
    return std::nullopt;
}

std::optional<int> Adjudicator::add(int whiteScore, int ply) {
    whiteWinning_ = whiteScore >= kWinScore ? whiteWinning_ + 1 : 0;
    blackWinning_ = whiteScore <= -kWinScore ? blackWinning_ + 1 : 0;
    const bool level = std::abs(whiteScore) <= kDrawScore && ply >= 2 * kDrawAfterMove;
    level_ = level ? level_ + 1 : 0;

    if (whiteWinning_ >= kWinPlies) return kWhiteWins;
    if (blackWinning_ >= kWinPlies) return kBlackWins;
    if (level_ >= kDrawPlies || ply >= kMaxGamePlies) return kDraw;
    return std::nullopt;
}

uint64_t gameSeed(uint64_t seed, uint64_t thread, uint64_t game) {
    uint64_t state = seed;
    state = splitMix(state) ^ thread;
    state = splitMix(state) ^ game;
    return splitMix(state);
}

std::optional<Game> Player::play(uint64_t seed, const std::atomic<bool>* stop) {
    Board board;
    std::vector<Key> history{board.key()};
    const int plies = kRandomPlies + static_cast<int>(splitMix(seed) & 1);
    for (int ply = 0; ply < plies; ++ply) {
        MoveList moves;
        generateLegalMoves(board, moves);
        if (moves.empty()) return std::nullopt;
        board.makeMove(moves[static_cast<size_t>(splitMix(seed) % moves.size())]);
        history.push_back(board.key());
    }
    if (ruleResult(board, history)) return std::nullopt;
    return playFrom(board, std::move(history), kMaxOpeningScore, stop);
}

std::optional<Game> Player::playFrom(Board board, std::vector<Key> history, int maxFirstScore,
                                     const std::atomic<bool>* stop) {
    // Nothing may carry over, or a game would depend on the ones before it
    tt_.clear();
    search_.clear();

    SearchLimits limits;
    limits.depth = kMaxDepth;
    limits.softNodes = nodes_;
    limits.nodes = kHardNodeFactor * nodes_;

    Game game{{}, kDraw, 0};
    Adjudicator adjudicator;
    bool first = true;
    std::optional<int> result = ruleResult(board, history);
    while (!result) {
        if (stop && *stop) return std::nullopt;

        const SearchInfo info = search_.think(board, limits, history);
        if (first && std::abs(info.score) > maxFirstScore) return std::nullopt;
        first = false;
        ++game.plies;

        // An unfinished depth may only know that the score is at least this good
        if (!info.lowerBound && keepPosition(board, info.bestMove, info.score)) {
            game.records.push_back(encode(board, info.score));
        }
        const bool white = board.sideToMove() == Colour::WHITE;
        result = adjudicator.add(white ? info.score : -info.score,
                                 static_cast<int>(history.size()) - 1);
        if (result) break;

        board.makeMove(info.bestMove);
        history.push_back(board.key());
        result = ruleResult(board, history);
    }

    game.whiteResult = *result;
    setResult(game.records, game.whiteResult);
    return game;
}

}  // namespace datagen

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "board.hpp"
#include "move.hpp"
#include "network.hpp"
#include "search.hpp"
#include "tt.hpp"

// =============================================================================
// Training data from games of the engine against itself: the record format, the
// rules that end a game or drop a position, and the player. No file I/O
// =============================================================================

namespace datagen {

// One position, 32 bytes, little-endian:
//   0  uint64    occupied squares, a1 = bit 0
//   8  16 bytes  4-bit piece codes (as Piece: 0-5 white PNBRQK, 6-11 black), in the
//                order of the occupied squares from the lowest, low nibble first
//  24  int16     score in centipawns, side to move's view
//  26  uint8     result: 0 loss, 1 draw, 2 win, side to move's view
//  27  uint8     side to move: 0 white, 1 black
//  28  uint8     half-move clock, saturated at 255
//  29  3 zero bytes
constexpr size_t kRecordSize = 32;
using Record = std::array<uint8_t, kRecordSize>;

// A game's result from White's view
constexpr int kBlackWins = 0;
constexpr int kDraw = 1;
constexpr int kWhiteWins = 2;

struct Position {
    std::array<Piece, 64> squares;
    int score;
    int result;
    Colour sideToMove;
    int halfmoveClock;
};

// 'board' must hold at most 32 pieces, as every game from the start position does
Record encode(const Board& board, int score);
Position decode(const Record& record);

// Fills in the result of every record of a finished game
void setResult(std::vector<Record>& records, int whiteResult);

// Quiet positions with a score that is no mate
bool keepPosition(const Board& board, Move best, int score);

// The result by the rules of chess, if the game is over. 'history' holds the key of
// every position of the game, the current one included
std::optional<int> ruleResult(const Board& board, const std::vector<Key>& history);

// Ends games whose result the search no longer doubts, and games that go on too long
class Adjudicator {
public:
    // Takes the score of each searched ply in turn, from White's view. 'ply' counts
    // the moves made since the start position
    std::optional<int> add(int whiteScore, int ply);

private:
    int whiteWinning_{0};  // Plies in a row
    int blackWinning_{0};
    int level_{0};
};

// Depends on nothing else, so that neither timing nor the other threads change a game
uint64_t gameSeed(uint64_t seed, uint64_t thread, uint64_t game);

struct Game {
    std::vector<Record> records;
    int whiteResult;
    int plies;  // Moves searched, the last one included
};

// Plays games with its own search and cache; the network is only read
class Player {
public:
    Player(const NN::Network* network, long long nodes, size_t hashMb = 8)
        : tt_(hashMb), search_(tt_, network), nodes_(nodes) {}

    // A game from a random opening. Nothing if the opening was discarded or 'stop' was set
    std::optional<Game> play(uint64_t seed, const std::atomic<bool>* stop = nullptr);

    // The same from 'board'; discarded if the first score exceeds 'maxFirstScore'
    std::optional<Game> playFrom(Board board, std::vector<Key> history, int maxFirstScore,
                                 const std::atomic<bool>* stop = nullptr);

private:
    TranspositionTable tt_;
    Search search_;
    long long nodes_;
};

}  // namespace datagen

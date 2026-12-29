// Turns "FEN<tab>cp" lines on stdin into fixed-size coefficient records on stdout
// for tune_eval.py. With --layout prints the weight layout instead

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>

#include "../include/evaluate.hpp"
#include "../include/movegen.hpp"

namespace {

constexpr int kSlots = 96;  // Non-zero coefficients a record holds

struct Record {
    std::int16_t cp;
    std::uint8_t phase;
    std::uint8_t drawish;  // Bit 0 White, bit 1 Black
    std::uint16_t index[kSlots];
    std::int8_t coeff[kSlots];
};
static_assert(sizeof(Record) == 4 + 3 * kSlots);

// In check, or a capture that takes more than it risks: the static score means little
bool isTactical(const Board& board) {
    if (isInCheck(board, board.sideToMove())) return true;
    constexpr int value[] = {1, 3, 3, 5, 9, 100};
    MoveList moves;
    generateCaptures(board, moves);
    for (const Move& m : moves) {
        if (m.flag() == MoveFlag::EN_PASSANT || !m.isCapture()) continue;
        const int victim = value[static_cast<int>(typeOf(board.pieceAt(m.to())))];
        const int attacker = value[static_cast<int>(typeOf(board.pieceAt(m.from())))];
        Board after = board;
        after.makeMove(m);
        if (victim > attacker || !isSquareAttacked(after, m.to(), after.sideToMove())) return true;
    }
    return false;
}

void printLayout() {
    using namespace Eval;
    const std::pair<const char*, int> groups[] = {
        {"material", kMaterial},       {"pst", kPst},
        {"bishop_pair", kBishopPair},  {"doubled", kDoubled},
        {"isolated", kIsolated},       {"passed", kPassed},
        {"knight_mob", kKnightMob},    {"bishop_mob", kBishopMob},
        {"rook_mob", kRookMob},        {"queen_mob", kQueenMob},
        {"rook_open", kRookOpen},      {"rook_half_open", kRookHalfOpen},
        {"shield_near", kShieldNear},  {"shield_far", kShieldFar},
        {"king_open", kKingOpen},      {"king_half_open", kKingHalfOpen},
        {"king_danger", kKingDanger},  {"tempo", kTempo},
        {"end", kParamCount}};
    for (const auto& [name, offset] : groups) std::printf("%s %d\n", name, offset);
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc > 1 && std::string_view(argv[1]) == "--layout") {
        printLayout();
        return 0;
    }
    std::ios_base::sync_with_stdio(false);
    Board board;
    std::string line;
    while (std::getline(std::cin, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos || !board.setFen(line.substr(0, tab))) continue;
        if (isTactical(board)) continue;

        const Eval::Trace trace = Eval::trace(board);
        Record record{};
        record.cp = static_cast<std::int16_t>(std::stoi(line.substr(tab + 1)));
        record.phase = static_cast<std::uint8_t>(trace.phase);
        record.drawish = static_cast<std::uint8_t>(trace.drawish[0] | (trace.drawish[1] << 1));
        int used = 0;
        bool fits = true;
        for (int p = 0; p < Eval::kParamCount && fits; ++p) {
            const int c = trace.coeff[static_cast<size_t>(p)];
            if (c == 0) continue;
            if (used == kSlots || c < -127 || c > 127) {
                fits = false;
                break;
            }
            record.index[used] = static_cast<std::uint16_t>(p);
            record.coeff[used++] = static_cast<std::int8_t>(c);
        }
        if (fits) std::fwrite(&record, sizeof(record), 1, stdout);
    }
    return 0;
}

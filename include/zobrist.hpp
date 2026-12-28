#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include "types.hpp"

class Board;

using Key = std::uint64_t;

namespace Zobrist {

namespace detail {

struct Keys {
    std::array<std::array<Key, 64>, 12> piece;
    std::array<Key, 16> castling;
    std::array<Key, 64> ep;
    Key side;
};

// std::mt19937_64 is not usable at compile time, so this repeats its standard-mandated
// recurrence: the keys, and so the transposition table's behaviour, stay the same
class ConstexprMt19937_64 {
public:
    constexpr explicit ConstexprMt19937_64(std::uint64_t seed) {
        state_[0] = seed;
        for (std::size_t i = 1; i < N; ++i) {
            state_[i] = 6364136223846793005ULL * (state_[i - 1] ^ (state_[i - 1] >> 62)) + i;
        }
    }

    constexpr std::uint64_t operator()() {
        constexpr std::uint64_t LOWER = 0x7FFFFFFFULL;
        std::uint64_t x = (state_[index_] & ~LOWER) | (state_[(index_ + 1) % N] & LOWER);
        std::uint64_t y = state_[(index_ + 156) % N] ^ (x >> 1) ^ ((x & 1) * 0xB5026F5AA96619E9ULL);
        state_[index_] = y;
        index_ = (index_ + 1) % N;

        y ^= (y >> 29) & 0x5555555555555555ULL;
        y ^= (y << 17) & 0x71D67FFFEDA60000ULL;
        y ^= (y << 37) & 0xFFF7EEE000000000ULL;
        return y ^ (y >> 43);
    }

private:
    static constexpr std::size_t N = 312;
    std::array<std::uint64_t, N> state_{};
    std::size_t index_{0};
};

constexpr Keys makeKeys() {
    ConstexprMt19937_64 rng(1070372ULL);  // Fixed seed: keys are identical across runs
    Keys keys{};
    for (auto& bySquare : keys.piece) {
        for (Key& key : bySquare) key = rng();
    }
    for (Key& key : keys.castling) key = rng();
    for (Key& key : keys.ep) key = rng();
    keys.side = rng();
    return keys;
}

// Built by the compiler: ready before main, with nothing to check on a lookup
inline constexpr Keys KEYS = makeKeys();

}  // namespace detail

// The keys need no start-up work any more; kept for existing callers
inline void initKeys() {}

// Retrieve keys for specific state elements
inline Key pieceKey(Piece p, Square s) {
    if (p == Piece::NONE || s == Square::SQ_NONE) return 0ULL;
    return detail::KEYS.piece[static_cast<std::size_t>(p)][static_cast<std::size_t>(s)];
}

inline Key castlingKey(CastlingRights cr) {
    return detail::KEYS.castling[static_cast<std::size_t>(cr)];
}

inline Key epKey(Square s) {
    if (s == Square::SQ_NONE) return 0ULL;
    return detail::KEYS.ep[static_cast<std::size_t>(s)];
}

inline Key sideKey() { return detail::KEYS.side; }

// Calculates the full 64-bit Zobrist hash of any given board state from scratch
Key computeHash(const Board& board);

}

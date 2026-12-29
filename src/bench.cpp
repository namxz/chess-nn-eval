#include "../include/bench.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <memory>
#include <ostream>

#include "../include/engine_session.hpp"

BenchResult runBench(int depth, std::ostream& out) {
    // A session of its own: no network is loaded and the caller's game is untouched
    auto session = std::make_unique<EngineSession>();
    BenchResult result{0, 0};
    std::chrono::steady_clock::duration searchTime{};

    for (size_t i = 0; i < kBenchPositions.size(); ++i) {
        // Nothing may carry over, or a count would depend on the positions before it
        session->newGame();
        session->setPosition(kBenchPositions[i]);

        auto start = std::chrono::steady_clock::now();
        SearchInfo info = session->search(depth);
        searchTime += std::chrono::steady_clock::now() - start;

        result.nodes += info.nodes;
        out << "position " << i + 1 << " nodes " << info.nodes << '\n' << std::flush;
    }

    result.elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(searchTime).count();
    // A very quick run can measure 0 ms
    long long nps = result.nodes * 1000 / std::max(result.elapsedMs, 1LL);

    out << "time " << result.elapsedMs << " ms\n";
    out << result.nodes << " nodes " << nps << " nps\n" << std::flush;
    return result;
}

int parseBenchDepth(std::string_view text) {
    int depth = 0;
    const char* end = text.data() + text.size();
    auto [parsed, error] = std::from_chars(text.data(), end, depth);
    bool valid = error == std::errc{} && parsed == end && depth > 0;
    return valid ? depth : kDefaultBenchDepth;
}

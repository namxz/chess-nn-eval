#pragma once

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "engine_session.hpp"

// =============================================================================
// SearchPool — "Lazy SMP": helper threads search the session's position with
// searches of their own and share only its transposition table and network. The
// session's search decides the limits, the output and the move. Native only.
// =============================================================================

class SearchPool {
public:
    static constexpr int kMaxThreads = 64;

    explicit SearchPool(EngineSession& session) : session_(session) {}

    // Threads a search uses, the session's included; clamped to 1..kMaxThreads.
    // This and clear() must not be called while search() runs
    void setThreads(int threads);
    int threads() const { return static_cast<int>(helpers_.size()) + 1; }

    // Forgets what the helpers learned from past searches
    void clear();

    // As EngineSession::search, with the helpers running until it ends. The node counts
    // are those of all threads; a node limit holds for the session's search alone
    SearchInfo search(const SearchLimits& limits, const DepthCallback& onDepth);

private:
    // On the heap, one each: a search is large, and its memory stays between moves
    struct Helper {
        Helper(TranspositionTable& tt, const NN::Network& network) : search(tt, &network) {}

        Search search;
        std::atomic<long long> nodes{0};
        std::thread thread{};
    };

    EngineSession& session_;
    std::vector<std::unique_ptr<Helper>> helpers_{};
    std::atomic<bool> stop_{false};  // Ends the helpers once the main search has

    void start();
    void join();
    long long helperNodes() const;
};

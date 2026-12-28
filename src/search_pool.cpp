#include "../include/search_pool.hpp"

#include <algorithm>
#include <new>
#include <system_error>

namespace {

constexpr int kHelperDepth = 64;  // As deep as 'go' goes: the stop flag ends them

}  // namespace

void SearchPool::setThreads(int threads) {
    const auto wanted = static_cast<size_t>(std::clamp(threads, 1, kMaxThreads) - 1);
    if (helpers_.size() > wanted) helpers_.resize(wanted);  // The others keep what they know
    try {
        while (helpers_.size() < wanted) {
            helpers_.push_back(std::make_unique<Helper>(session_.table(), session_.network()));
        }
    } catch (const std::bad_alloc&) {
        // Search with as many as fit; threads() tells how many that are
    }
}

void SearchPool::clear() {
    for (auto& helper : helpers_) helper->search.clear();
}

SearchInfo SearchPool::search(const SearchLimits& limits, const DepthCallback& onDepth) {
    if (helpers_.empty()) return session_.search(limits, onDepth);

    stop_ = false;
    for (auto& helper : helpers_) helper->nodes = 0;

    // Also if the search or a report throws, no helper outlives this function
    struct Joiner {
        SearchPool& pool;
        ~Joiner() { pool.join(); }
    } joiner{*this};

    // The helpers start at the first report: by then the main search has aged the table,
    // which they read. A search about to end is not held up by them: past half of its
    // nodes, it will not finish another depth
    bool started = false;
    auto report = [&](const SearchInfo& info) {
        const bool ending = info.depth == 0 || info.depth >= limits.depth ||
                            (limits.nodes > 0 && info.nodes >= limits.nodes / 2);
        if (!started && !ending) {
            start();
            started = true;
        }
        SearchInfo total = info;
        total.nodes += helperNodes();
        if (onDepth) onDepth(total);
    };

    SearchInfo info = session_.search(limits, report);
    join();
    info.nodes += helperNodes();  // Exact now that they have ended
    return info;
}

void SearchPool::start() {
    for (size_t i = 0; i < helpers_.size(); ++i) {
        Helper& helper = *helpers_[i];
        SearchLimits limits{kHelperDepth, 0, 0};
        limits.stop = &stop_;
        limits.helper = static_cast<int>(i) + 1;
        limits.nodeCounter = &helper.nodes;
        // The session's position and history do not change while it searches
        try {
            helper.thread = std::thread([this, &helper, limits] {
                Board board = session_.board();
                helper.nodes = helper.search.think(board, limits, session_.gameHistory()).nodes;
            });
        } catch (const std::system_error&) {
            return;  // The system has no more threads: search with those there are
        }
    }
}

void SearchPool::join() {
    stop_ = true;
    for (auto& helper : helpers_) {
        if (helper->thread.joinable()) helper->thread.join();
    }
}

long long SearchPool::helperNodes() const {
    long long nodes = 0;
    for (const auto& helper : helpers_) nodes += helper->nodes.load(std::memory_order_relaxed);
    return nodes;
}

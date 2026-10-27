#include <iostream>

#include "../include/uci.hpp"

// =============================================================================
// Main Entry Point
// =============================================================================

int main() {
    // Optimize standard I/O streams for high-throughput pipe communication
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    // Instantiate engine controller and start the UCI listener loop
    UCI uci;
    uci.loop();

    return 0;
}

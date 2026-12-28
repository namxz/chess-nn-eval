#!/usr/bin/env bash
# Builds build/fast/chess_nn_eval for this computer alone: with all its instructions, and
# optimised by a recorded run. About 20% faster than the normal build, same moves. Needs GCC
#   tools/build_fast.sh [weights.bin]
set -euo pipefail
weights=${1:+$(realpath "$1")}
[ -z "$weights" ] || [ -f "$weights" ] || { echo "no such file: $weights" >&2; exit 1; }
cd "$(dirname "$0")/.."
engine=build/fast/chess_nn_eval
profile=$PWD/build/fast/profile

build() {
    cmake -S . -B build/fast -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF \
        -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CXX_FLAGS="-march=native -fprofile-dir=\"$profile\" $1"
    cmake --build build/fast --parallel --target chess_nn_eval
}

rm -rf "$profile"
build "-fprofile-generate -fprofile-update=atomic"
{
    echo "bench 9"
    if [ -n "$weights" ]; then
        echo "setoption name EvalFile value $weights"
        echo "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        echo "go depth 11"
        echo "position startpos moves e2e4 c7c5"
        echo "go depth 11"
    fi
    echo "quit"
} | "$engine" > /dev/null
build "-fprofile-use -Wno-missing-profile"
"$engine" bench | tail -1

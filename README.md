# chess-nn-eval

> A UCI-compatible chess engine written in C++ with neural-network-based position evaluation.
> The NN evaluator is trained from scratch in Python (see [nn-core-numpy](https://github.com/namxz/nn-core-numpy)) and its weights are exported and loaded into the engine at runtime.

---

## Overview

This project combines two components built from scratch:

| Component | Language | Repo |
|---|---|---|
| Chess engine (board, move gen, search, UCI) | C++ | **this repo** |
| Neural network core & training pipeline | Python / NumPy | [nn-core-numpy](https://github.com/namxz/nn-core-numpy) |

The engine uses a **bitboard-based** board representation and **alpha-beta search** with iterative deepening. Instead of a hand-crafted evaluation function, it queries a small neural network trained to score positions from the side to move's perspective.

---

## Architecture

```
nn-core-numpy/
└── export_perspective.py ──► weights.bin
                                   │
                                   ▼
chess-nn-eval/
├── src/
│   ├── board.cpp       — bitboard board representation + FEN parsing
│   ├── movegen.cpp     — attack tables and legal move generation
│   ├── search.cpp      — iterative deepening alpha-beta search
│   ├── see.cpp         — static exchange evaluation
│   ├── evaluate.cpp    — classical evaluation, weights fitted on data (see tools/)
│   ├── engine_session.cpp — I/O-free engine API (game state + search)
│   ├── uci.cpp         — UCI protocol loop
│   ├── search_pool.cpp — helper threads of the native program
│   └── nn/
│       └── network.cpp — quantised two-perspective network, updated incrementally
└── include/            — public headers
```

---

## Features

- [x] Bitboards with magic lookups, legal move generation, incremental Zobrist hashing
- [x] Principal variation search with iterative deepening, aspiration windows and quiescence search
- [x] Pruning and reductions: null move, reverse futility, futility, late moves, static exchange evaluation
- [x] Check and singular extensions
- [x] Move ordering by cached move, exchanges, killers, and butterfly, continuation and capture history
- [x] Correction of the evaluation by what past searches found in similar positions
- [x] Neural network with king zones and output buckets, updated incrementally, integers only
- [x] Classical evaluation as a fallback, with weights fitted on data
- [x] Several threads (Lazy SMP), pondering, thinking time that follows how settled the best move is
- [x] Draws by repetition, fifty moves and insufficient material; wins simple endgames against a bare king
- [x] Self-play data generator and a WebAssembly build
- [ ] Opening book *(planned)*
- [ ] Endgame tablebase probing *(planned)*

### Strength

Measured on one laptop (Ryzen 9 8945HS), one thread, 16 MB hash, with a network of 512 neurons:

| Opponent | Time per side | Games | Result |
|---|---|---|---|
| This engine before the 2026-12 rework | 3 s + 0.03 s per move | 100 | 100 wins |
| Stockfish limited to 3190 (`UCI_Elo`, its highest limit) | 5 s + 0.05 s per move | 200 | 76 wins, 92 draws, 32 losses (+78 ± 37 Elo) |

Stockfish's limit is calibrated for slower games, so the second row is a comparison and not a rating.

---

## Prerequisites

| Tool | Minimum version |
|---|---|
| C++ compiler (GCC / Clang / MSVC) | C++20 |
| CMake | 3.20 |
| Git | any |

---

## Building

```bash
# 1. Clone the repository
git clone https://github.com/namxz/chess-nn-eval.git
cd chess-nn-eval

# 2. Configure (Debug or Release)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# 3. Build
cmake --build build --parallel

# 4. Run
./build/chess_nn_eval
```

For matches on your own computer, `tools/build_fast.sh [weights.bin]` builds `build/fast/chess_nn_eval` with all of its instructions and a recorded profile (GCC only). It plays the same moves about 20% faster, but may not run elsewhere.

### Benchmark

```bash
./build/chess_nn_eval bench [depth]
```

Searches a fixed set of positions with the classical evaluation, then exits. The last line is `<nodes> nodes <nps> nps`; the node count depends only on the search, the evaluation and the depth, so a change in it means the engine plays differently. Without a valid depth it uses the default, 8. `bench [depth]` also works as a command inside a UCI session.

### Running tests

```bash
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

### Training data

`cmake -S . -B build -DBUILD_TOOLS=ON` adds `datagen`, which plays the engine against itself and writes quiet positions with score and result, 32 bytes each (`tools/datagen.hpp`):
`./build/datagen --out data/gen --weights weights.bin --threads 4 --positions 10000000 --seed 1` (Ctrl-C stops it cleanly; every run needs a new seed, the same one repeats its games).

It also adds `quiet_filter` (not on Windows), which keeps the positions of prepared data that are not in check and have no promotion and no capture that wins material. Run it after preparing and before training, `./build/quiet_filter --in data/all --out data/quiet --threads 4` (the output folder must exist, and `result.npy` is not carried over); a network trained this way gained 38 Elo (±30, 300 games) over one trained on everything.

### WebAssembly build

Built and tested with Emscripten **7.0.5**; with the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) active:

```bash
emcmake cmake -S . -B build/wasm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/wasm
```

This produces `build/wasm/chess-engine.js` (an ES module) and `chess-engine.wasm`, which run in a single-threaded module Web Worker. The C API is documented in `include/engine_api.h`; its TypeScript types are in `wasm/chess-engine.d.ts`.

> **Evaluation:** The module is built with WebAssembly SIMD (`-msimd128`). It uses the classical evaluation unless the page loads a version 2 or 3 `weights.bin` with `chess_load_weights`.

---

## Using with a Chess GUI

The engine speaks the **Universal Chess Interface (UCI)** protocol. To use it:

1. Build the engine (see above)
2. Open a UCI-compatible GUI such as [Arena](http://www.playwitharena.de/) or [Cute Chess](https://cutechess.com/)
3. Add the engine executable (`chess_nn_eval`) via the GUI's engine manager
4. The GUI handles the rest — time controls, game recording, analysis

The search runs on its own thread, so commands are read while it thinks. An `info` line follows each completed depth.

| Command | Behaviour |
|---|---|
| `go` with `depth`, `nodes`, `movetime` or a clock | Searches to that limit; a bare `go` searches to depth 4 |
| `go infinite` | Searches until `stop`, and holds `bestmove` back until then |
| `go ponder ...` | Searches without limits until `ponderhit`, from which the clock given applies, or `stop` |
| `stop` | `bestmove` within milliseconds; depth 1 is always finished first |
| `isready` | Answers at once, also during a search |

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 16 | Transposition table in MiB, 1 to 1024 |
| `Threads` | 1 | Threads searching one position, 1 to 64 |
| `EvalFile` | `weights.bin` | Network weights, see below |
| `Ponder` | false | Tells the engine that the GUI may send `go ponder` |

With `Threads` above 1, helper threads search the same position and share only the transposition table and the network ("Lazy SMP"), so two searches of one position need not agree. The first thread decides the limits and the move. `nodes` and `nps` count all threads, while `go nodes N` limits the first thread alone, so the total is larger; with one thread it is exact and repeatable. Each extra thread takes about 1.5 MB. `bench` always uses one thread.

`position`, `setoption`, `ucinewgame`, `eval`, `bench` and another `go` stop a running search first. At `quit` or the end of input, an infinite or pondering search is stopped, while a depth, node or `movetime` limit is still searched to the end, so that piping `go depth 12` then `quit` works. `quit` also stops a clock search, but the end of input lets it finish. For a prompt exit in every case, send `stop` before `quit`.

The WebAssembly build has no threads: `chess_search` runs to its limit, as before.

---

## Neural Network Integration

The network has 768 inputs (piece and square) per king zone → H hidden neurons, computed once from each side's point of view with shared weights (Black's view swaps the colours and flips the board) → one output over both halves, side to move first, with a squared clipped ReLU. The score is in centipawns for the side to move.

A version 3 file adds three things:

- **Mirroring:** a view whose own king is on files a–d also swaps the files, so that the king is always on e–h.
- **King zones:** the mirrored king's square picks one of K sets of input weights (K ≤ 16) through a 32-entry table stored in the file. The trainer's default has four: the castled corner (g–h) and the centre (e–f) on ranks 1–2, ranks 3–4, and the rest.
- **Output buckets:** one of O sets of output weights (O ≤ 8), chosen by the number of pieces: `min(O - 1, (pieces - 2) / 4)`.

H is 256 or 512. A version 2 file has H = 256, one zone, no mirroring and one output.

Inference is integer only. The search keeps one hidden layer per view, mirroring and king zone, each with the position it was computed for, and applies just the pieces that differ; a king that changes zone simply switches to another of them.

The weights are not part of this repository. They are read from `weights.bin` in the working directory at startup. Another file can be chosen with `setoption name EvalFile value <path>`; the `eval` command prints the static evaluation of the current position. Train and export the file with [nn-core-numpy](https://github.com/namxz/nn-core-numpy) (`export_perspective.py`, which writes version 3, or version 2 for a network trained with `--format 2`).

### File formats (little-endian)

Both start with the magic `0x4E4E4556` and the version, as uint32.

**Version 3** holds integers that are used as they are:

| Field | Type | Count |
|---|---|---|
| H, K, O | uint32 | 3 |
| Zone by mirrored king square (rank × 4 + file − 4; ranks and files from 0) | uint8 | 32 |
| Layer 1 weights (a row per feature: zone × 768 + piece × 64 + square) | int16 | K × 768 × H |
| Layer 1 biases | int16 | H |
| Output weights (per bucket, side to move's half first) | int16 | O × 2H |
| Output biases | int32 | O |

Layer 1 is scaled by 255, the output weights by 64 and the output biases by 255 × 64, the output layer per 400 centipawns. The file's length must match its header exactly, and every table entry must be below K.

**Version 2** holds floats, after the version:

| Field | Type | Count |
|---|---|---|
| Layer 1 weights (a row per feature) | float32 | 768 × 256 |
| Layer 1 biases | float32 | 256 |
| Output weights, in centipawns (side to move's half first) | float32 | 512 |
| Output bias, in centipawns | float32 | 1 |

On load these are quantised (layer 1 by 255, output weights by 64/400, output bias by 255 × 64/400) and saturate at the integer limits.

> **Compatibility:** Files of any other version, including version 1, are rejected, and the engine keeps its previous evaluation (classical at startup).

---

## Project Roadmap

| Phase | Status | Description |
|---|---|---|
| 1 | ✅ Completed | Project setup: CMake, README, CI |
| 2 | ✅ Completed | Bitboard utilities |
| 3 | ✅ Completed | Board representation + FEN parsing |
| 4 | ✅ Completed | Move generation |
| 5 | ✅ Completed | Alpha-beta search with transposition table (Zobrist hashing) |
| 6 | ✅ Completed | NN evaluation integration |
| 7 | ✅ Completed | UCI protocol |
| 8 | ✅ Completed | Search optimisations (Move ordering, NMP, LMR, Repetition detection) |
| 9 | ✅ Completed | Two-perspective network with incremental updates, trained on 208 million public positions and refined with 44 million from self-play |
| 10 | ✅ Completed | Second round of search improvements, each kept only after a match |
| 11 | ✅ Completed | Several threads, pondering, self-play data |

---

## Contributing

This is a personal learning project. Issues and discussion are welcome, but unsolicited PRs may not be merged.

---

## License

[MIT](LICENSE)

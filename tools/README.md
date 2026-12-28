# Tuning the evaluation

`tune_eval.py` fits `src/eval_weights.inc` to Stockfish scores ([Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations)); it needs numpy, pyarrow, ideally cupy, and a checkout of nn-core-numpy.
Build its data tool with `cmake -S . -B build/tune -DBUILD_TOOLS=ON && cmake --build build/tune --target eval_features`, then run
`python tools/tune_eval.py data.parquet --tool build/tune/eval_features --dataset-repo ../nn-core-numpy --work /tmp/tune --out src/eval_weights.inc` (`--report`: held-out error per term; after changing a term, empty the work directory).

# Training on quiet positions

`quiet_filter` (`quiet_filter.hpp`) reads a folder with `indices.npy` and `score.npy` from nn-core-numpy's preparation scripts and writes the quiet rows to another one; it does not carry `result.npy` over. Run it before training: it gained 38 Elo (±30, 300 games).

# Tuning the evaluation

`tune_eval.py` fits `src/eval_weights.inc` to Stockfish scores ([Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations)); it needs numpy, pyarrow, ideally cupy, and a checkout of nn-core-numpy.
Build its data tool with `cmake -S . -B build/tune -DBUILD_TUNING=ON && cmake --build build/tune --target eval_features`, then run
`python tools/tune_eval.py data.parquet --tool build/tune/eval_features --dataset-repo ../nn-core-numpy --work /tmp/tune --out src/eval_weights.inc` (`--report`: held-out error per term; after changing a term, empty the work directory).

"""
Fits the weights of src/evaluate.cpp to Stockfish evaluations and writes
src/eval_weights.inc. See tools/README.md.

The evaluation is linear in the weights (given the phase), so the coefficients
of each position are computed once by the eval_features tool, and Adam then
minimises the squared error of sigmoid(eval/400) against sigmoid(cp/400).
Needs numpy, pyarrow and preferably cupy; reuses the position filter of
nn-core-numpy (nn/dataset.py); the tool also drops positions that are in check or
have a winning capture, as the engine does not judge those by evaluation alone.
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    import cupy as xp
except ImportError:
    xp = np

SLOTS, MAX_PHASE, DRAWISH_DIVISOR, SCALE = 96, 24, 8, 400
RECORD = np.dtype([("cp", "<i2"), ("phase", "u1"), ("drawish", "u1"),
                   ("index", "<u2", SLOTS), ("coeff", "i1", SLOTS)])
MOBILITY = ["knight_mob", "bishop_mob", "rook_mob", "queen_mob"]

# Cumulative groups of terms, in the order they are reported
STAGES = [
    ("material + tapered tables", ["material", "pst"]),
    ("+ tempo", ["tempo"]),
    ("+ bishop pair", ["bishop_pair"]),
    ("+ pawn structure", ["doubled", "isolated", "passed"]),
    ("+ mobility", MOBILITY),
    ("+ rook files", ["rook_open", "rook_half_open"]),
    ("+ pawn shield and king files", ["shield_near", "shield_far", "king_open",
                                      "king_half_open"]),
    ("+ attacks on the king", ["king_danger"]),
]
PIECE_VALUES = [100, 320, 330, 500, 900]

# Strength of the two priors, as a number of positions they are worth
L2_PRIOR, SMOOTH_PRIOR = 50, 2000
PRIOR_UNIT = 3e-7


def write_fens(parquet, dataset_repo, path, wanted):
    """Writes 'FEN<tab>White cp' lines of quiet positions, spread over all row groups."""
    sys.dont_write_bytecode = True  # Leave the other checkout untouched
    sys.path.insert(0, dataset_repo)
    from nn.dataset import CP_LIMIT, MIN_PIECES, PADDING, noisy_best_move, parse_fens

    file = pq.ParquetFile(parquet)
    per_group = wanted // file.num_row_groups + 1
    total = 0
    with open(path, "w") as out:
        for group in range(file.num_row_groups):
            taken = 0
            for batch in file.iter_batches(1 << 18, row_groups=[group],
                                           columns=["fen", "line", "cp", "mate"]):
                fen, cp = batch.column("fen"), batch.column("cp")
                # Only the first row of a run of equal FENs, which is the deepest
                keep = np.ones(len(fen), dtype=bool)
                keep[1:] = pc.not_equal(fen.slice(1), fen.slice(0, len(fen) - 1)) \
                             .to_numpy(zero_copy_only=False)
                keep &= batch.column("mate").is_null().to_numpy(zero_copy_only=False)
                keep &= cp.is_valid().to_numpy(zero_copy_only=False)
                cp = cp.fill_null(0).to_numpy(zero_copy_only=False)
                keep &= np.abs(cp) <= CP_LIMIT
                rows = np.flatnonzero(keep)
                indices, black = parse_fens(fen.take(pa.array(rows)), skip_overfull=True)
                quiet = (indices != PADDING).sum(axis=1) >= MIN_PIECES
                quiet &= ~noisy_best_move(indices, black, batch.column("line").take(pa.array(rows)))
                rows = rows[quiet][:per_group - taken]
                for text, score in zip(fen.take(pa.array(rows)).to_pylist(), cp[rows]):
                    out.write(f"{text}\t{score}\n")
                taken += len(rows)
                if taken >= per_group:
                    break
            total += taken
    print(f"{total:,} quiet positions from {file.num_row_groups} row groups", flush=True)


def layout_of(tool):
    lines = subprocess.run([tool, "--layout"], check=True, capture_output=True, text=True).stdout
    names, offsets = zip(*(line.split() for line in lines.split("\n") if line))
    offsets = [int(o) for o in offsets]
    return {n: range(a, b) for n, a, b in zip(names, offsets, offsets[1:])}, offsets[-1]


def basis(layout, size, groups, linear_mobility=False):
    """Matrix from free parameters to weights: unused groups stay zero."""
    columns = []
    for name in groups:
        span = layout[name]
        if linear_mobility and name in MOBILITY:
            column = np.zeros(size, np.float32)
            column[span] = np.arange(len(span))
            columns.append(column)
        else:
            columns += list(np.eye(size, dtype=np.float32)[span])
    return xp.asarray(np.stack(columns, axis=1))


class Data:
    def __init__(self, records):
        self.index = xp.asarray(records["index"])
        self.coeff = xp.asarray(records["coeff"])
        self.target = 1 / (1 + xp.exp(-xp.asarray(records["cp"], xp.float32) / SCALE))
        self.phase = xp.asarray(records["phase"], xp.float32) / MAX_PHASE
        self.drawish = xp.asarray(records["drawish"])
        self.count = len(records)

    def predict(self, weights, rows):
        index, coeff = self.index[rows], self.coeff[rows].astype(xp.float32)
        phase = self.phase[rows]
        score = (weights[0][index] * coeff).sum(axis=1) * phase \
              + (weights[1][index] * coeff).sum(axis=1) * (1 - phase)
        strong = xp.where(score > 0, 1, 2).astype(xp.uint8)
        factor = xp.where(self.drawish[rows] & strong, 1 / DRAWISH_DIVISOR, 1).astype(xp.float32)
        return score * factor, factor, index, coeff, phase

    def error(self, weights, batch=1 << 16):
        total = 0.0
        for start in range(0, self.count, batch):
            rows = slice(start, start + batch)
            score = self.predict(weights, rows)[0]
            total += float(((1 / (1 + xp.exp(-score / SCALE)) - self.target[rows]) ** 2).sum())
        return total / self.count


def fit(train, layout, size, matrix, epochs, batch=1 << 16, rate=4.0):
    ridge = np.zeros(size, np.float32)
    for name in ["pst", "passed", "king_danger", *MOBILITY]:
        ridge[layout[name]] = L2_PRIOR * PRIOR_UNIT / train.count
    second = []  # Second differences keep neighbouring table entries close
    for name in [*MOBILITY, "king_danger"]:
        for i in layout[name][1:-1]:
            row = np.zeros(size, np.float32)
            row[[i - 1, i, i + 1]] = 1, -2, 1
            second.append(row)
    second = np.stack(second)
    smooth = xp.asarray(second.T @ second) * (SMOOTH_PRIOR * PRIOR_UNIT / train.count)
    ridge = xp.asarray(ridge)

    theta = xp.zeros((2, matrix.shape[1]), xp.float32)
    for piece, value in enumerate(PIECE_VALUES):  # Start from the usual material values
        theta[:, piece] = value
    momentum, variance = xp.zeros_like(theta), xp.zeros_like(theta)
    random = np.random.default_rng(1)
    starts = np.arange(0, train.count - batch + 1, batch)
    steps, step = epochs * len(starts), 0
    for _ in range(epochs):
        for start in random.permutation(starts):
            step += 1
            weights = (matrix @ theta.T).T
            rows = slice(int(start), int(start) + batch)
            score, factor, index, coeff, phase = train.predict(weights, rows)
            predicted = 1 / (1 + xp.exp(-score / SCALE))
            slope = 2 * (predicted - train.target[rows]) * predicted * (1 - predicted) \
                  * factor / (SCALE * batch)
            gradient = xp.stack([
                xp.bincount(index.ravel(), ((slope * p)[:, None] * coeff).ravel(), size)
                for p in (phase, 1 - phase)]).astype(xp.float32)
            gradient += 2 * ridge * weights + 2 * (smooth @ weights.T).T
            gradient = (matrix.T @ gradient.T).T

            momentum = 0.9 * momentum + 0.1 * gradient
            variance = 0.999 * variance + 0.001 * gradient ** 2
            decay = 0.5 * (1 + np.cos(np.pi * step / steps)) * 0.98 + 0.02
            theta -= rate * decay * (momentum / (1 - 0.9 ** step)) \
                   / (xp.sqrt(variance / (1 - 0.999 ** step)) + 1e-10)
    return (matrix @ theta.T).T


def centre(weights, layout, frequency):
    """Moves the mean of each table into the material value, which changes no score."""
    weights = weights.copy()
    spans = [(layout["pst"][64 * p: 64 * p + 64], p) for p in range(6)]
    spans += [(layout[name], p + 1) for p, name in enumerate(MOBILITY)]
    for span, piece in spans:
        span = np.array(span)
        seen = span[frequency[span] > 0]
        if len(seen) == 0:
            continue
        for phase in range(2):
            mean = np.average(weights[phase, seen], weights=frequency[seen])
            if not weights[phase, span].any():
                continue
            weights[phase, seen] -= mean
            if piece < 5:  # One king each: its mean cancels out
                weights[phase, layout["material"][piece]] += mean
    return weights


def write_tables(path, weights, layout, note):
    values = np.rint(weights).astype(int)
    lines = [f"// Generated by tools/tune_eval.py, fitted on {note}",
             "// {middlegame, endgame} in centipawns; tables of squares start at a1",
             "// clang-format off",
             "constexpr Weight kWeights[] = {"]
    for name, span in layout.items():
        parts = [span[i:i + 64] for i in range(0, len(span), 64)]
        for number, part in enumerate(parts):
            piece = ["pawn", "knight", "bishop", "rook", "queen", "king"][number]
            lines.append(f"    // {name}" + (f", {piece}" if name == "pst" else ""))
            for i in range(0, len(part), 8):
                lines.append("    " + " ".join(
                    f"S({values[0, p]:4},{values[1, p]:4})," for p in part[i:i + 8]))
    lines += ["};", "// clang-format on",
              "static_assert(std::size(kWeights) == kParamCount, \"Fit the weights again\");", ""]
    with open(path, "w") as out:
        out.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("parquet")
    parser.add_argument("--tool", required=True, help="the built eval_features")
    parser.add_argument("--dataset-repo", required=True, help="checkout of nn-core-numpy")
    parser.add_argument("--work", required=True, help="directory for the extracted positions")
    parser.add_argument("--positions", type=int, default=3_000_000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out", help="write the fitted tables here")
    parser.add_argument("--stages", type=int, help="write the tables of the first N stages only")
    parser.add_argument("--report", action="store_true", help="held-out error of each stage")
    args = parser.parse_args()

    os.makedirs(args.work, exist_ok=True)
    fens = os.path.join(args.work, "positions.tsv")
    features = os.path.join(args.work, "features.bin")
    if not os.path.exists(features):
        write_fens(args.parquet, args.dataset_repo, fens, args.positions)
        with open(fens, "rb") as source, open(features + ".tmp", "wb") as out:
            subprocess.run([args.tool], stdin=source, stdout=out, check=True)
        os.replace(features + ".tmp", features)

    layout, size = layout_of(args.tool)
    records = np.fromfile(features, RECORD)
    records = records[np.random.default_rng(0).permutation(len(records))]
    held = len(records) // 20
    test, train = Data(records[:held]), Data(records[held:])
    print(f"{train.count:,} training and {test.count:,} held-out positions")

    def run(groups, **options):
        weights = fit(train, layout, size, basis(layout, size, groups, **options), args.epochs)
        return weights, test.error(weights)

    if args.report:
        groups = []
        for name, added in STAGES:
            groups = groups + added
            print(f"{name:34} {run(groups)[1]:.6f}", flush=True)
        print(f"{'all, mobility linear':34} {run(groups, linear_mobility=True)[1]:.6f}")
        for name, removed in STAGES[1:]:
            rest = [g for g in groups if g not in removed]
            print(f"{'all without ' + name[2:]:34} {run(rest)[1]:.6f}", flush=True)

    if args.out:
        groups = [g for _, added in STAGES[:args.stages] for g in added]
        weights = run(groups)[0]
        frequency = sum(np.bincount(records["index"][i:i + 100_000].ravel(),
                                    (records["coeff"][i:i + 100_000] != 0).ravel(), size)
                        for i in range(0, len(records), 100_000))
        host = weights if xp is np else weights.get()
        rounded = np.rint(centre(host, layout, frequency))
        write_tables(args.out, rounded, layout,
                     f"{train.count:,} quiet positions of {os.path.basename(args.parquet)}")
        print(f"held-out error of the rounded tables: {test.error(xp.asarray(rounded, xp.float32)):.6f}")


if __name__ == "__main__":
    main()

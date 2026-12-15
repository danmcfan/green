"""Compare tree counts on unseen places in the last year using cached extracts only.

From backend/ run uv run python ../docs/research/scripts/model_capacity.py
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from green.grid import spatial_blocks
from green.store import Store
from green.train import assign_folds, build_rows, gbm, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../data/conus"))
    parser.add_argument("--cell-fraction", type=float, default=0.01)
    args = parser.parse_args()
    store = Store(args.data)
    rows = build_rows(store, cell_fraction=args.cell_fraction, seed=0)
    blocks = spatial_blocks(store.grid(), block_km=200)
    folds = assign_folds(blocks, n_folds=5, seed=0)[rows.row, rows.col]
    last = rows.year == rows.year.max()
    print(f"{len(rows.y):,} rows, holding out {rows.year.max()} and each fold", flush=True)
    for trees in (100, 300):
        errors = []
        start = perf_counter()
        for fold in np.unique(folds):
            train = rows.take(~last & (folds != fold))
            test = rows.take(last & (folds == fold))
            model = gbm(seed=0).set_params(model__max_iter=trees)
            model.fit(train.x, train.y, model__sample_weight=train.weight)
            score = metrics(test.y, model.predict(test.x))
            errors.append(score["rmse"])
            print(
                f"Fold {fold} • {model['model'].n_iter_} trees • RMSE {score['rmse']:.6f}",
                flush=True,
            )
        print(
            f"{trees} max • mean RMSE {np.mean(errors):.6f} • {perf_counter() - start:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

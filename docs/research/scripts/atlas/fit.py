"""Reproduce the published XGBoost fit and the three error maps from rows.npz."""

import argparse
import gc
import json
from pathlib import Path
from time import monotonic

import numpy as np
import xgboost as xgb

PARAMS = dict(
    objective="reg:squarederror",
    tree_method="hist",
    seed=0,
    max_depth=10,
    eta=0.05,
    min_child_weight=100,
    subsample=0.85,
    colsample_bytree=0.85,
)


def score(y, pred, near, block):
    error = (pred - y).astype("d")
    ids, ix, count = np.unique(block[near], return_inverse=True, return_counts=True)
    rmses = np.sqrt(np.bincount(ix, weights=error[near] ** 2) / count)
    return dict(
        n=len(y),
        rmse=float(np.mean(error**2) ** 0.5),
        mae=float(np.mean(abs(error))),
        near_rmse=float(np.mean(error[near] ** 2) ** 0.5),
        blocks={
            str(b): dict(rmse=float(r), cells=int(c))
            for b, r, c in zip(ids, rmses, count, strict=True)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--fit", action="store_true", help="also fit the production model")
    args = parser.parse_args()
    arrays = np.load("rows.npz")
    X = np.ascontiguousarray(arrays["x"].T)
    y, w, year, folds, near, blocks = [
        arrays[k] for k in ("y", "w", "year", "fold", "near", "block")
    ]
    names = arrays["features"].tolist()
    assert np.isfinite(X).all() and np.isfinite(y).all()
    past = year < 2013
    assert np.array_equal(np.unique(year), np.arange(2008, 2014))

    def fit(mask):
        d = xgb.QuantileDMatrix(
            X[mask], label=y[mask], weight=w[mask], feature_names=names, nthread=args.threads
        )
        booster = xgb.train(
            dict(PARAMS, device=args.device, nthread=args.threads), d, num_boost_round=500
        )
        assert (
            args.device in json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        )
        return booster

    if args.fit:
        print("production", len(y), flush=True)
        full = fit(slice(None))
        full.save_model("green.ubj")
        np.save("sample.npy", full.predict(xgb.DMatrix(X[::10007], feature_names=names)))
        del full
        gc.collect()
    for fold in [None, 0, 1, 2, 3, 4]:
        dest = Path(f"validation-{fold}.json")
        start = monotonic()
        train = past if fold is None else past & (folds != fold)
        print("fit", fold, train.sum(), flush=True)
        model = fit(train)
        tests = (
            {"temporal": ~past}
            if fold is None
            else {"spatial": past & (folds == fold), "combined": ~past & (folds == fold)}
        )
        result = {}
        for name, mask in tests.items():
            preds = model.predict(xgb.DMatrix(X[mask], feature_names=names, nthread=args.threads))
            result[name] = score(y[mask], preds, near[mask], blocks[mask])
            np.save(f"{name}-{fold}.npy", preds)
            print(name, result[name]["rmse"], round(monotonic() - start, 2), flush=True)
        dest.write_text(json.dumps(result))
        del model
        gc.collect()
    print("complete", flush=True)


if __name__ == "__main__":
    main()

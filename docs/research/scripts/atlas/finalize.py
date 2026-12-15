"""Train the locked blend and validate on 2014 or rebuild the spatial holdouts."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from compare import THREADS, dump, load, log, metrics, neural, tree

CHOICE = "blend50"
PREVIOUS = "d8ba0260d7cef0b70e781ec63ebfcd1c5d5c7285054af029c4b25ab1bc06ca83"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blend(x, y, w, names, test, *, save=False):
    torch.cuda.empty_cache()
    m = tree(x, y, w, names, 10, 500)
    if save:
        m.save_model("candidate.ubj")
    trees = m.predict(xgb.DMatrix(test, feature_names=names, nthread=THREADS))
    del m
    gc.collect()
    network = neural(x, y, w, test, save=save)
    return {"water10_500": trees, "mlp": network, CHOICE: (trees + network) * 0.5}


def later(data):
    x, y, w, _, _, _, names = data
    b = np.load("extra.npz")
    n = len(b["sample"])
    ix = np.flatnonzero(b["valid14"])
    test = np.column_stack(
        (b["x14"][:, ix].T, b["topography"][:, ix % n].T, b["water"][:, 72 * n + ix].T)
    )
    assert len(ix) == 2772654 and np.isfinite(test).all()
    if digest("green.ubj") != PREVIOUS:
        raise ValueError("Expected the published XGBoost model for the baseline")
    m = xgb.Booster()
    m.load_model("green.ubj")
    m.set_param({"device": "cuda", "nthread": THREADS})
    matrix = xgb.DMatrix(test[:, :25], feature_names=names[:25], nthread=THREADS)
    preds = {"atlas": m.predict(matrix)}
    preds.update(blend(x, y, w, names, test, save=True))
    np.savez("predictions2014.npz", **preds)
    # Use the observations only after freezing predictions and weights.
    target, adj = b["y14"][ix], np.load("near.npz")["near"][ix % n]
    assert np.isfinite(target).all()
    result = {}
    for k, p in preds.items():
        result[k] = metrics(target, p, adj)
        result[k]["months"] = [
            metrics(target[t], p[t], adj[t]) for t in [ix // n == i for i in range(12)]
        ]
        log("2014", k, result[k]["rmse"])
    files = {f: digest(f) for f in ("network.npz", "candidate.ubj")}
    dump(
        "test2014.json",
        dict(choice=CHOICE, train=len(y), features=names, files=files, scores=result),
    )


def region(data, group):
    x, y, w, years, groups, near, names = data
    train = (years < 2013) & (groups != group)
    test = groups == group
    log("training", group, train.sum())
    pred = blend(x[train], y[train], w[train], names, x[test])[CHOICE]
    result = {}
    for name, select in [("spatial", years < 2013), ("combined", years == 2013)]:
        keep = select & test
        p = pred[select[test]]
        np.save(f"{name}-{group}.npy", p)
        result[name] = metrics(y[keep], p, near[keep])
    dump(f"group-{group}.json", result)
    log("saved", group, result["combined"]["rmse"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["later", "regions"])
    stage = parser.parse_args().stage
    for name in ["screen", "confirm"]:
        if json.loads(Path(f"{name}.json").read_text())["choice"] != CHOICE:
            parser.error("Expected the registered 50/50 configuration")
    data = load(1.0)
    if stage == "later":
        later(data)
    else:
        for group in range(5):
            region(data, group)
            gc.collect()


if __name__ == "__main__":
    main()

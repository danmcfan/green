"""Run from backend/ with the same Store and run directory used by prepare.py."""

import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb

from green import pipeline
from green.store import Store
from green.train import INPUT_LAYERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    s = Store(args.store)
    root = args.run
    a = np.load(root / "rows.npz")
    c = np.load(root / "coordinates.npz")
    model = xgb.Booster()
    model.load_model(root / "green.ubj")
    model.set_param({"device": "cpu"})
    if model.feature_names != list(INPUT_LAYERS) or list(a["features"]) != model.feature_names:
        parser.error("The model and map inputs use different columns.")
    if c["blocks"].shape != s.grid().shape or s.years("ndvi") != list(range(2008, 2014)):
        parser.error("Wrong atlas grid or years.")
    np.testing.assert_allclose(
        model.inplace_predict(a["x"].T[::10007], validate_features=False),
        np.load(root / "sample.npy"),
        atol=3e-6,
    )
    year, folds = a["year"], a["fold"]
    indices, preds, names = [], [], []
    for fold in [None, 0, 1, 2, 3, 4]:
        masks = (
            {"temporal": year == 2013}
            if fold is None
            else {
                "spatial": (year < 2013) & (folds == fold),
                "combined": (year == 2013) & (folds == fold),
            }
        )
        for name, mask in masks.items():
            pred = np.load(root / f"{name}-{fold}.npy")
            index = np.flatnonzero(mask)
            if pred.shape != index.shape or not np.isfinite(pred).all():
                parser.error(f"Invalid predictions for {name}, fold {fold}.")
            indices.append(index)
            preds.append(pred)
            names.append(np.full(len(pred), name))
    ix = np.concatenate(indices)
    s.save(
        "train/held_out",
        year=year[ix],
        month=c["month"][ix],
        row=c["row"][ix],
        col=c["col"][ix],
        observed=a["y"][ix],
        predicted=np.concatenate(preds),
        holdout=np.concatenate(names),
    )
    s.save("train/blocks", blocks=c["blocks"], folds=c["folds"])
    pipeline.predict_with(s, lambda x: model.inplace_predict(x, validate_features=False))
    pipeline.crop_effects(s)


if __name__ == "__main__":
    main()

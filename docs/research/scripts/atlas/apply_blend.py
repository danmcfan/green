"""Apply the frozen blend to the atlas and rebuild the three regional holdouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from augment import TERRAIN, WATER
from compare import TERRAIN as TERRAIN_NAMES
from compare import WATER as WATER_NAMES
from compare import load_network

from green import pipeline
from green.store import Store
from green.train import INPUT_LAYERS, natural_cells, year_inputs


def augmented_inputs(store, cells):
    terrain = store.load("additional/terrain", *TERRAIN)
    relief = np.stack([terrain[k][cells] for k in TERRAIN], axis=-1)
    for year, base in year_inputs(store, cells):
        data = store.load(f"additional/{year}", *WATER)
        water = np.stack([data[k][:, cells] for k in WATER], axis=-1)
        # Older extracts can encode missing water fields as scaled int16 fill values.
        for idx, scale in enumerate(WATER.values()):
            column = water[:, :, idx]
            column[column == np.float32(-32768 * scale)] = np.nan
        topo = np.broadcast_to(relief, (12, *relief.shape))
        yield year, np.concatenate((base, topo, water), axis=-1)


def predictor(root):
    info = json.loads((root / "test2014.json").read_text())
    columns = [*INPUT_LAYERS, *TERRAIN_NAMES, *WATER_NAMES]
    if info["choice"] != "blend50" or info["features"] != columns:
        raise ValueError("Unexpected blend or input columns")
    for name in ["network.npz", "candidate.ubj"]:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != info["files"][name]:
            raise ValueError(f"Incorrect weights for {name}")
    booster = xgb.Booster()
    booster.load_model(root / "candidate.ubj")
    booster.set_param({"device": "cpu", "nthread": 6})
    if booster.feature_names != columns or booster.num_boosted_rounds() != 500:
        raise ValueError("Unexpected XGBoost feature order or tree count")
    neural = load_network(root / "network.npz")

    def estimate(x):
        trees = booster.inplace_predict(x, validate_features=False)
        mixed = (trees + neural(x)) * 0.5
        if not np.isfinite(mixed).all():
            raise ValueError("Non-finite estimate for complete inputs")
        return mixed

    return estimate


def holdouts(store, root):
    """2014 tests time alone. Each group tests space alone and space with 2013 excluded."""
    a = np.load(root / "rows.npz")
    coords = np.load(root / "coordinates.npz")
    yr, fold = a["year"], a["fold"]
    observed = a["y"]
    row, col, month = coords["row"], coords["col"], coords["month"]
    cells = natural_cells(store)
    if not np.array_equal(coords["folds"][row, col], fold):
        raise ValueError("Training coordinates have different folds")
    r, c = np.nonzero(cells)
    later = store.load("additional/observed_2014", "ndvi")["ndvi"][:, cells]
    m, k = np.nonzero(np.isfinite(later))
    extra = np.load(root / "extra.npz")
    np.testing.assert_array_equal(extra["valid14"], np.isfinite(later).ravel())
    np.testing.assert_array_equal(extra["y14"][extra["valid14"]], later[m, k])
    predicted = np.load(root / "predictions2014.npz")["blend50"]
    if predicted.shape != k.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid 2014 predictions")
    parts = [
        dict(
            year=np.full(len(m), 2014, dtype="i2"),
            month=m.astype("u1"),
            row=r[k].astype("i2"),
            col=c[k].astype("i2"),
            observed=later[m, k],
            predicted=predicted,
            holdout=np.full(len(m), "temporal"),
        )
    ]
    for group in range(5):
        for name, when in [("spatial", yr < 2013), ("combined", yr == 2013)]:
            mask = (fold == group) & when
            p = np.load(root / f"{name}-{group}.npy")
            if p.shape != (int(mask.sum()),) or not np.isfinite(p).all():
                raise ValueError(f"Invalid {name} predictions, group {group}")
            parts.append(
                dict(
                    year=yr[mask],
                    month=month[mask],
                    row=row[mask],
                    col=col[mask],
                    observed=observed[mask],
                    predicted=p,
                    holdout=np.full(len(p), name),
                )
            )
    store.save(
        "train/held_out", **{key: np.concatenate([d[key] for d in parts]) for key in parts[0]}
    )
    store.save("train/blocks", blocks=coords["blocks"], folds=coords["folds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stage", choices=["predict", "errors", "all"], default="all")
    args = parser.parse_args()
    store = Store(args.store)
    if store.years("ndvi") != list(range(2008, 2014)):
        parser.error("Use the 2008–2013 atlas extract")
    if args.stage != "errors":
        pipeline.predict_with(store, predictor(args.run), inputs_for_years=augmented_inputs)
    if args.stage != "predict":
        holdouts(store, args.run)
        pipeline.crop_effects(store)


if __name__ == "__main__":
    main()

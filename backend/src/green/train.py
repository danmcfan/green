"""Train the natural-cover NDVI model and report honest scores (docs/research §5–6)."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from green.crops import near_farm
from green.grid import spatial_blocks
from green.land import land_cells
from green.ndvi import quality_weight
from green.sources import CLIMATE_LAYERS, COVER_CLASSES, SOIL_LAYERS
from green.store import Store

logger = logging.getLogger(__name__)

# Mean of a climate layer over the months before each month: soil and plants lag the weather.
RECENT_LAYERS = {
    "recent_prcp": ("climate_prcp", 3),
    "recent_prcp_1m": ("climate_prcp", 1),
    "recent_tmax": ("climate_tmax", 3),
    "recent_vp": ("climate_vp", 3),
}
INPUT_LAYERS = (*SOIL_LAYERS, *CLIMATE_LAYERS, *RECENT_LAYERS, "month_sin", "month_cos")
# A cell trains the model only when natural cover fills most of it (docs/research §4).
NATURAL_SHARE = 0.75
HELD_OUT_YEARS = 3
# Issue #26: the Input layers predict the Departure when, holding out each year in turn, the
# mean temporal Departure R² reaches PASS_MEAN and at least PASS_ABOVE_ZERO of the years
# (5 of 6) score above 0.
PASS_MEAN = 0.10
PASS_ABOVE_ZERO = 5 / 6
# Unseen places (spatial blocks), unseen years, and both at once.
HOLDOUTS = ("spatial", "temporal", "combined")
# Rows the Departure skill models fit and score on: a fixed-seed sample keeps train fast
# (docs/research/departure-skill.md used every row and took 1.5 hours).
DEPARTURE_SAMPLE = 1_000_000


def input_stack(
    soil: dict[str, np.ndarray],
    climate: dict[str, np.ndarray],
    last_year: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Stack one year of Input layers for a grid or a flat selection of cells.

    `last_year` is the previous year's climate, for the recent layers early in the year; without
    it, those months' recent layers are NaN.
    """
    shape = climate[CLIMATE_LAYERS[0]].shape
    angle = 2 * np.pi * np.arange(shape[0]) / 12
    angle = angle.reshape((shape[0],) + (1,) * (len(shape) - 1))
    columns = [np.broadcast_to(soil[name], shape) for name in SOIL_LAYERS]
    columns += [climate[name] for name in CLIMATE_LAYERS]
    columns += [_recent(climate, last_year, *spec) for spec in RECENT_LAYERS.values()]
    columns += [np.broadcast_to(f(angle), shape) for f in (np.sin, np.cos)]
    # float32 halves the memory of a run's rows; the data come from float32 extracts anyway.
    return np.stack(columns, axis=-1, dtype=np.float32)


def _recent(
    climate: dict[str, np.ndarray],
    last_year: dict[str, np.ndarray] | None,
    layer: str,
    months: int,
) -> np.ndarray:
    values = climate[layer]
    before = (
        last_year[layer][-months:]
        if last_year is not None
        else np.full((months, *values.shape[1:]), np.nan)
    )
    window = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([before, values]), months, axis=0
    )
    return window[:-1].mean(axis=-1)


def year_inputs(store: Store, cells: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Build inputs only for selected cells, in row-major order, with one read per year."""
    soil = {name: data[cells] for name, data in store.load("soil", *SOIL_LAYERS).items()}
    recent = {name for name, _ in RECENT_LAYERS.values()}
    lookback = max(months for _, months in RECENT_LAYERS.values())
    previous = None
    last = None
    for year in store.years("ndvi"):
        if previous != year - 1:
            path = f"climate/{year - 1}"
            last = (
                {k: v[-lookback:, cells] for k, v in store.load(path, *recent).items()}
                if store.path(path).exists()
                else None
            )
        climate = {
            k: v[:, cells] for k, v in store.load(f"climate/{year}", *CLIMATE_LAYERS).items()
        }
        yield year, input_stack(soil, climate, last)
        last = {k: climate[k][-lookback:].copy() for k in recent}
        previous = year


def natural_cells(store: Store) -> np.ndarray:
    return (
        store.load("land_cover", "natural_share")["natural_share"] >= NATURAL_SHARE
    ) & land_cells(store)


def run_size(
    natural_share: np.ndarray, farm: np.ndarray, blocks: np.ndarray, years: list[int]
) -> dict:
    """The counts issue #15 uses to judge whether a run is big enough to trust its scores."""
    natural = natural_share >= NATURAL_SHARE
    per_block = np.unique(blocks[natural], return_counts=True)[1]
    near_per_block = np.unique(blocks[near_farm(farm, natural)], return_counts=True)[1]
    return {
        "natural_cells": int(natural.sum()),
        "blocks_with_50_natural_cells": int((per_block >= 50).sum()),
        "blocks_with_25_natural_cells_next_to_farm": int((near_per_block >= 25).sum()),
        "years": years,
    }


@dataclass
class Rows:
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    year: np.ndarray
    month: np.ndarray
    row: np.ndarray
    col: np.ndarray

    def take(self, keep: np.ndarray) -> Rows:
        return Rows(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))


def sample_cells(cells: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """A fixed-seed random `fraction` of the True `cells`; every cell when `fraction` is 1."""
    if not 0 < fraction <= 1:
        raise ValueError(f"cell fraction must be in (0, 1], not {fraction}")
    if fraction == 1:
        return cells
    return cells & (np.random.default_rng(seed).random(cells.shape) < fraction)


def build_rows(store: Store, cell_fraction: float = 1, seed: int = 0) -> Rows:
    """One row per natural cell, year and month that has Observed NDVI and every Input layer.

    With `cell_fraction` below 1, only a fixed-seed sample of the natural cells gives rows, each
    with all its years and months, so Spatial blocks and year holdouts still work.
    """
    natural = sample_cells(natural_cells(store), cell_fraction, seed)
    parts = []
    row, col = np.nonzero(natural)
    for year, x in year_inputs(store, natural):
        observed = store.load(f"ndvi/{year}")
        y = observed["ndvi"][:, natural]
        keep = ~np.isnan(y) & ~np.isnan(x).any(axis=-1)
        month, cell = np.nonzero(keep)
        parts.append(
            Rows(
                x[keep],
                y[keep],
                quality_weight(np.nan_to_num(observed["good_share"][month, row[cell], col[cell]])),
                np.full(len(month), year),
                month,
                row[cell],
                col[cell],
            )
        )
    return Rows(
        *(np.concatenate([getattr(p, f) for p in parts]) for f in Rows.__dataclass_fields__)
    )


def assign_folds(blocks: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold of each item, with all items of one block in the same fold."""
    unique, index = np.unique(blocks, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    return (order % min(n_folds, len(unique)))[index]


def held_out_years(years: list[int], n: int = HELD_OUT_YEARS) -> list[int]:
    """The last n years, kept for the temporal test; at least one year is left to train on."""
    n = min(n, max(len(years) // 4, 1))
    return sorted(years)[-n:]


def _r2(error: np.ndarray, total: float) -> float:
    return float(1 - (error**2).sum() / total) if total else float("nan")


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - observed
    total = ((observed - observed.mean()) ** 2).sum()
    return {
        "rmse": float(np.sqrt((error**2).mean())),
        "mae": float(np.abs(error).mean()),
        "r2": _r2(error, total),
    }


def gbm(seed: int) -> Pipeline:
    return Pipeline(
        [("scale", StandardScaler()), ("model", HistGradientBoostingRegressor(random_state=seed))]
    )


def _fit(model: Pipeline, rows: Rows) -> Pipeline:
    return model.fit(rows.x, rows.y, model__sample_weight=rows.weight)


def _predict_all(train: Rows, tests: list[Rows], seed: int) -> list[dict[str, np.ndarray]]:
    """Score multiple holdouts sharing a training set with a single fit per model."""
    mean = np.average(train.y, weights=train.weight)
    ridge = _fit(Pipeline([("scale", StandardScaler()), ("model", Ridge())]), train)
    model = _fit(gbm(seed), train)
    return [
        {
            "mean": np.full(len(test.y), mean),
            "ridge": ridge.predict(test.x),
            "gbm": model.predict(test.x),
        }
        for test in tests
    ]


def _predict_departure(train: Rows, test: Rows, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Temporal baseline and its correction. Unseen places have no such history."""
    usual = _climatology(train, test, fallback=np.average(train.y, weights=train.weight))
    departure = _training_departures(train)
    valid = ~np.isnan(departure)
    if not valid.any():
        return usual, usual
    model = gbm(seed).fit(
        train.x[valid], departure[valid], model__sample_weight=train.weight[valid]
    )
    return usual, usual + model.predict(test.x)


def _climatology(train: Rows, test: Rows, fallback: np.ndarray | float) -> np.ndarray:
    """Mean `train` NDVI for each `test` row's cell and month, or `fallback` where it has none."""
    dims = (
        max(train.row.max(), test.row.max()) + 1,
        max(train.col.max(), test.col.max()) + 1,
        12,
    )
    train_key = np.ravel_multi_index((train.row, train.col, train.month), dims)
    test_key = np.ravel_multi_index((test.row, test.col, test.month), dims)
    unique, group, counts = np.unique(train_key, return_inverse=True, return_counts=True)
    means = np.bincount(group, weights=train.y) / counts
    index = np.clip(np.searchsorted(unique, test_key), 0, len(unique) - 1)
    return np.where(unique[index] == test_key, means[index], fallback)


def _training_departures(train: Rows) -> np.ndarray:
    """Each row's Observed NDVI minus the mean for its cell and month over the other training years.

    Leaving the row's own year out keeps it from pulling its climatology toward itself, which
    would shrink the Departures. NaN where no other year has that cell and month.
    """
    key = _cell_key(train)
    cell_month = np.unique(key, return_inverse=True)[1]
    own_year = np.unique(key * 10_000 + train.year, return_inverse=True)[1]
    return _departures(train, cell_month, own_year, np.ones(len(key), bool))


def _departure_r2(observed: np.ndarray, predicted: np.ndarray, usual: np.ndarray) -> float:
    """R² of the Departure from `usual`; 0 for predicting no Departure, 1 for a perfect one."""
    return _r2(predicted - observed, ((observed - usual) ** 2).sum())


def _summarise(per_fold: list[dict[str, dict[str, float]]]) -> dict:
    return {
        model: {
            name: {
                "mean": float(np.mean([f[model][name] for f in per_fold])),
                "std": float(np.std([f[model][name] for f in per_fold])),
            }
            for name in ("rmse", "mae", "r2")
        }
        for model in per_fold[0]
    }


def evaluate(
    rows: Rows, folds: np.ndarray, test_years: list[int], seed: int
) -> tuple[dict, HeldOut, np.ndarray, np.ndarray]:
    """Scores for spatial-only, temporal-only and combined holdouts.

    Also returns every held-out row, its model prediction and its holdout (one of
    HOLDOUTS), for the error on natural cells next to farm land (ADR 0006). A row of a
    held-out year appears twice: once unseen in time only, once unseen in both.
    """
    is_test_year = np.isin(rows.year, test_years)
    report: dict = {"test_years": test_years, "folds": int(folds.max()) + 1}

    logger.info("Fitting unseen-years holdout (test years %s)", test_years)
    past = rows.take(~is_test_year)
    test = rows.take(is_test_year)
    temporal = _predict_all(past, [test], seed)[0]
    temporal["climatology"], temporal["climatology_gbm"] = _predict_departure(past, test, seed)
    report["temporal"] = _summarise([{m: metrics(test.y, p) for m, p in temporal.items()}])
    report["temporal_departure_r2"] = {
        m: _departure_r2(test.y, p, temporal["climatology"]) for m, p in temporal.items()
    }
    past_index, test_index = np.flatnonzero(~is_test_year), np.flatnonzero(is_test_year)
    held_out = [(test_index, temporal["gbm"], "temporal")]
    del temporal, past, test
    past_folds, test_folds = folds[past_index], folds[test_index]
    if report["folds"] < 2:
        logger.warning("Only one spatial block: skipping spatial and combined holdouts")
        return report, *_held_out_rows(rows, held_out)

    spatial, combined = [], []
    for k in range(report["folds"]):
        logger.info("Fitting spatial fold %d of %d", k + 1, report["folds"])
        held = past_index[past_folds == k]
        unseen = test_index[test_folds == k]
        groups = [(held, "spatial", spatial), (unseen, "combined", combined)]
        groups = [group for group in groups if len(group[0])]
        if not groups:
            continue
        predictions = _predict_all(
            rows.take(past_index[past_folds != k]),
            [rows.take(index) for index, _, _ in groups],
            seed,
        )
        for (index, name, scores), estimates in zip(groups, predictions, strict=True):
            held_out.append((index, estimates["gbm"], name))
            observed = rows.y[index]
            scores.append({m: metrics(observed, p) for m, p in estimates.items()})
    if spatial:
        report["spatial"] = _summarise(spatial)
    if combined:
        report["combined"] = _summarise(combined)
    return report, *_held_out_rows(rows, held_out)


def leave_one_year_out(rows: Rows, seed: int) -> dict:
    """Temporal Departure R² of climatology_gbm with each year held out in turn (issue #26)."""
    scores = {}
    for year in np.unique(rows.year).tolist():
        logger.info("Fitting leave-one-year-out holdout (year %d)", year)
        is_year = rows.year == year
        test = rows.take(is_year)
        usual, predicted = _predict_departure(rows.take(~is_year), test, seed)
        scores[year] = _departure_r2(test.y, predicted, usual)
    mean = float(np.mean(list(scores.values())))
    above_zero = sum(s > 0 for s in scores.values())
    return {
        "years": scores,
        "mean": mean,
        "above_zero": above_zero,
        "passes": mean >= PASS_MEAN and above_zero >= PASS_ABOVE_ZERO * len(scores),
    }


def departure_skill(
    rows: Rows, folds: np.ndarray, seed: int, sample: int = DEPARTURE_SAMPLE
) -> dict:
    """How much of the Departure the Input layers predict on unseen years, places and both.

    As docs/research/departure-skill.md: the Departure is Observed NDVI minus the mean for the
    cell and month over the other years; R² is against predicting no Departure, weighted by
    Observed NDVI quality. Each test fits the GBM on training Departures (baselines from every
    training row) and scores held-out rows, both drawn from a fixed-seed sample of `sample` rows.
    """
    key = _cell_key(rows)
    cell_month = np.unique(key, return_inverse=True)[1]
    own_year = np.unique(key * 10_000 + rows.year, return_inverse=True)[1]
    del key
    picked = np.sort(
        np.random.default_rng(seed).choice(len(rows.y), min(sample, len(rows.y)), replace=False)
    )
    target = _departures(rows, cell_month, own_year, np.ones(len(rows.y), bool))[picked]
    years, fold_ids = np.unique(rows.year), np.unique(folds)
    sampled_year, sampled_fold = rows.year[picked], folds[picked]
    results: dict[str, list[dict]] = {}

    def score(name: str, departure: np.ndarray, train: np.ndarray, test: np.ndarray) -> None:
        fit = train & ~np.isnan(departure)
        check = test & ~np.isnan(target)
        if not fit.any() or not check.any():
            return
        logger.info("Fitting Departure skill, %s test %d", name, len(results.get(name, [])) + 1)
        indices = picked[fit]
        model = gbm(seed).fit(
            rows.x[indices], departure[fit], model__sample_weight=rows.weight[indices]
        )
        indices = picked[check]
        results.setdefault(name, []).append(
            _departure_score(target[check], model.predict(rows.x[indices]), rows.weight[indices])
        )

    # Every month of a cell belongs to the same fold. Excluding other places never
    # changes that cell's history. Compute baselines just once per excluded year,
    # using every row before sampling, and keep only sample-sized split masks.
    if len(fold_ids) > 1:
        for k in fold_ids:
            score("unseen_places", target, sampled_fold != k, sampled_fold == k)
    if len(years) > 1:
        for year in years:
            departure = _departures(rows, cell_month, own_year, rows.year != year)[picked]
            test = sampled_year == year
            score("unseen_years", departure, ~test, test)
            if len(fold_ids) > 1:
                for k in fold_ids:
                    held = sampled_fold == k
                    score("unseen_years_and_places", departure, ~test & ~held, test & held)

    report: dict = {"sample_rows": len(picked)}
    for holdout, scores in results.items():
        report[holdout] = {
            name: float(np.mean([s[name] for s in scores])) for name in ("r2", "rmse", "rmse_zero")
        } | {"above_zero": sum(s["r2"] > 0 for s in scores), "tests": len(scores)}
    return report


def _cell_key(rows: Rows) -> np.ndarray:
    return (rows.row.astype(np.int64) * (rows.col.max() + 1) + rows.col) * 12 + rows.month


def _departures(
    rows: Rows, cell_month: np.ndarray, own_year: np.ndarray, use: np.ndarray
) -> np.ndarray:
    """Each row's Observed NDVI minus the mean for its cell and month over the other years of
    the `use` rows; NaN where none of them has another year."""
    n_cm, n_own = cell_month.max() + 1, own_year.max() + 1
    others_sum = (
        np.bincount(cell_month[use], rows.y[use], n_cm)[cell_month]
        - np.bincount(own_year[use], rows.y[use], n_own)[own_year] * use
    )
    others_count = (
        np.bincount(cell_month[use], minlength=n_cm)[cell_month]
        - np.bincount(own_year[use], minlength=n_own)[own_year] * use
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(others_count > 0, rows.y - others_sum / others_count, np.nan)


def _departure_score(observed: np.ndarray, predicted: np.ndarray, weight: np.ndarray) -> dict:
    """Weighted R² and RMSE of a predicted Departure, and the RMSE of predicting none."""
    error, total = (weight * (predicted - observed) ** 2).sum(), (weight * observed**2).sum()
    return {
        "r2": float(1 - error / total) if total else float("nan"),
        "rmse": float(np.sqrt(error / weight.sum())),
        "rmse_zero": float(np.sqrt(total / weight.sum())),
    }


@dataclass
class HeldOut:
    """Only the observation and coordinates are needed after scoring."""

    y: np.ndarray
    year: np.ndarray
    month: np.ndarray
    row: np.ndarray
    col: np.ndarray


def _held_out_rows(
    rows: Rows,
    parts: list[tuple[np.ndarray, np.ndarray, str]],
) -> tuple[HeldOut, np.ndarray, np.ndarray]:
    index = np.concatenate([i for i, _, _ in parts])
    held = HeldOut(*(getattr(rows, f)[index] for f in HeldOut.__dataclass_fields__))
    predicted = np.concatenate([p for _, p, _ in parts])
    holdout = np.concatenate([np.full(len(p), name) for _, p, name in parts])
    return held, predicted, holdout


def _log_departure_skill(skill: dict) -> None:
    for holdout in ("unseen_years", "unseen_places", "unseen_years_and_places"):
        if holdout in skill:
            s = skill[holdout]
            logger.info(
                "Departure skill, %s: mean R² %.3f, RMSE %.4f vs %.4f predicting 0, "
                "%d of %d tests above 0",
                holdout.replace("_", " "),
                s["r2"],
                s["rmse"],
                s["rmse_zero"],
                s["above_zero"],
                s["tests"],
            )


def train(
    store: Store,
    model_path: Path,
    block_km: float = 200,
    n_folds: int = 5,
    seed: int = 0,
    cell_fraction: float = 1,
) -> dict:
    """Evaluate, then fit the final model on every row and save it with its scaler and metadata.

    `cell_fraction` below 1 trains on a fixed-seed sample of the natural cells, to fit in memory.
    """
    rows = build_rows(store, cell_fraction, seed)
    if not len(rows.y):
        raise ValueError(
            f"no natural cells (natural cover ≥ {NATURAL_SHARE:.0%}) with Observed NDVI to train on"
        )
    years = np.unique(rows.year).tolist()
    blocks = spatial_blocks(store.grid(), block_km)
    cell_folds = assign_folds(blocks.ravel(), n_folds, seed).reshape(blocks.shape)
    folds = cell_folds[rows.row, rows.col]
    test_years = held_out_years(years)

    logger.info(
        "Evaluating on %d rows from %d years (%.0f%% of natural cells)",
        len(rows.y),
        len(years),
        100 * cell_fraction,
    )
    report, held_out, predicted, holdout = evaluate(rows, folds, test_years, seed)
    report["cell_fraction"] = cell_fraction
    report["rows"] = len(rows.y)
    store.save(
        "train/held_out",
        year=held_out.year,
        month=held_out.month,
        row=held_out.row,
        col=held_out.col,
        observed=held_out.y,
        predicted=predicted,
        holdout=holdout,
    )
    store.save("train/blocks", blocks=blocks, folds=cell_folds)
    del held_out, predicted, holdout

    if len(years) > 1:
        report["leave_one_year_out"] = leave_one_year_out(rows, seed)
    report["departure_skill"] = departure_skill(rows, folds, seed)
    _log_departure_skill(report["departure_skill"])
    land_cover = store.load("land_cover")
    farm = land_cover["cover_class"] == COVER_CLASSES.index("farm")
    report["run_size"] = run_size(land_cover["natural_share"], farm, blocks, years)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Fitting final model on all %d rows", len(rows.y))
    joblib.dump(
        {
            # The pipeline holds the fitted scaler and model together.
            "pipeline": _fit(gbm(seed), rows),
            "input_layers": INPUT_LAYERS,
            "metadata": {
                "trained_at": datetime.now(UTC).isoformat(),
                "years": years,
                "rows": len(rows.y),
                "cell_fraction": cell_fraction,
                "block_km": block_km,
                "n_folds": n_folds,
                "seed": seed,
                "natural_share": NATURAL_SHARE,
                "grid": store.grid().to_dict(),
            },
            "metrics": report,
        },
        model_path,
    )
    return report

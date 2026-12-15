"""Screen six held-out years or repeat the comparison on all eligible cells."""

import argparse
import gc
import json
from pathlib import Path
from time import monotonic

import numpy as np

WATER = ["soil_water_mm", "water_deficit_mm", "pdsi", "vpd_kpa"]
TERRAIN = ["elevation_m", "elevation_sd_m"]
BASE = "atlas"
BLENDS = {"blend25": 0.25, "blend50": 0.5}
TREES = {"atlas": (25, 10, 500), "terrain": (27, 10, 500)}
for depth in [8, 10]:
    for rounds in [250, 500, 750]:
        TREES[f"water{depth}_{rounds}"] = (31, depth, rounds)
DATA = Path(".")
THREADS = 5
T0 = monotonic()


def log(*args):
    print(round(monotonic() - T0, 1), *args, flush=True)


def dump(path, obj):
    out = Path(path)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


def metrics(y, p, near):
    e = p.astype("d") - y
    assert e.shape == y.shape and np.isfinite(e).all() and near.any()
    return dict(
        n=len(e),
        near_n=int(near.sum()),
        rmse=float(np.mean(e**2) ** 0.5),
        mae=float(abs(e).mean()),
        near_rmse=float(np.mean(e[near] ** 2) ** 0.5),
        bias=float(e.mean()),
    )


def load(fraction):
    a, b = np.load(DATA / "rows.npz"), np.load(DATA / "extra.npz")
    n = len(b["sample"])
    # Unfiltered month-major indices give the same cell order in all arrays.
    valid = np.load(DATA / "keep.npz")["keep"]
    assert valid.size == n * 72 and valid.sum() == 16141580
    chosen = b["sample"] < fraction
    raw_idx = np.flatnonzero(valid & np.tile(chosen, 72))
    # The prepared table omits rows without a valid reading.
    assert len(a["year"]) == valid.sum()
    idx = np.flatnonzero(np.tile(chosen, 72)[valid])
    year, group, y, w, near = [a[k][idx] for k in ["year", "fold", "y", "w", "near"]]
    assert np.array_equal(year, 2008 + raw_idx // (n * 12))
    x = np.column_stack(
        (a["x"][:, idx].T, b["topography"][:, raw_idx % n].T, b["water"][:, raw_idx].T)
    )
    names = a["features"].tolist() + TERRAIN + WATER
    assert x.shape == (len(y), len(names)) and len(names) == 31 and np.isfinite(x).all()
    assert np.isfinite(y).all() and (w > 0).all()
    log("loaded", int(chosen.sum()), "cells", len(y), "rows")
    return x, y, w, year, group, near, names


def tree(x, y, w, names, depth, rounds):
    import xgboost as xgb

    d = xgb.QuantileDMatrix(x, label=y, weight=w, feature_names=names, nthread=THREADS)
    booster = xgb.train(
        dict(
            objective="reg:squarederror",
            tree_method="hist",
            seed=0,
            max_depth=depth,
            eta=0.05,
            min_child_weight=100,
            subsample=0.85,
            colsample_bytree=0.85,
            device="cuda",
            nthread=THREADS,
        ),
        d,
        num_boost_round=rounds,
    )
    assert "cuda" in json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    return booster


def network(width):
    from torch import nn

    return nn.Sequential(
        nn.Linear(width, 192),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(192, 128),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )


def neural(x, y, w, test, *, save=False):
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(2)
    X, Y, W = [
        torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device="cuda")
        for v in [x, y, w]
    ]
    sd, mu = torch.std_mean(X, dim=0)
    sd.clamp_(min=1e-6)
    X.sub_(mu).div_(sd)
    ys, ym = torch.std_mean(Y)
    Y.sub_(ym).div_(ys)
    net = network(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.005, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=0.00015)
    for _epoch in range(28):
        for i in torch.randperm(len(X), device="cuda").split(8192):
            opt.zero_grad(set_to_none=True)
            pred = net(X[i]).flatten()
            loss = ((pred - Y[i]).square() * W[i]).mean()
            loss.backward()
            opt.step()
        schedule.step()
    net.eval()
    if save:
        weights = {k: v.cpu().numpy() for k, v in net.state_dict().items()}
        np.savez(
            "network.npz",
            mu=mu.cpu().numpy(),
            sd=sd.cpu().numpy(),
            ym=ym.cpu().numpy(),
            ys=ys.cpu().numpy(),
            **weights,
        )
    with torch.inference_mode():
        t = torch.as_tensor(test, device="cuda")
        return (
            torch.cat([net((part - mu) / sd).flatten() * ys + ym for part in t.split(32768)])
            .cpu()
            .numpy()
        )


def load_network(path):
    """Evaluate the saved linear layers and SiLU activations without a GPU runtime."""
    with np.load(path, allow_pickle=False) as arrays:
        state = dict(arrays)

    def predict(x):
        out = np.empty(len(x), dtype=np.float32)
        for start in range(0, len(x), 32768):
            batch = slice(start, start + 32768)
            value = (x[batch] - state["mu"]) / state["sd"]
            for index in (0, 3, 6, 8):
                value = value @ state[f"{index}.weight"].T + state[f"{index}.bias"]
                if index != 8:
                    # SiLU(x) = x * sigmoid(x). Large negative inputs saturate at zero.
                    with np.errstate(over="ignore"):
                        value /= 1 + np.exp(-value)
            out[batch] = value[:, 0] * state["ys"] + state["ym"]
        return out

    return predict


def evaluate(data, year, mode, choice=None):
    x, y, w, years, groups, near, names = data
    fold = (year - 2008) % 5
    train = (years != year) & (groups != fold)
    test = years == year
    unseen = groups[test] == fold
    target, adj = y[test], near[test]
    scores = {}
    start = monotonic()

    def record(name, p):
        scores[name] = dict(
            joint=metrics(target[unseen], p[unseen], adj[unseen]),
            known=metrics(target[~unseen], p[~unseen], adj[~unseen]),
        )
        log(year, name, round(scores[name]["joint"]["rmse"], 6))

    tr, te = x[train], x[test]
    yt, wt = y[train], w[train]
    log("train", year, fold, len(tr))
    if mode in ["reference", "reference-full"]:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler(copy=False)
        m = HistGradientBoostingRegressor(random_state=0)
        m.fit(scaler.fit_transform(tr[:, :25]), yt, sample_weight=wt)
        record("hist", m.predict(scaler.transform(te[:, :25])))
    else:
        import torch
        import xgboost as xgb

        torch.cuda.empty_cache()
        # Every point on a boosting path uses the same fitted prefix.
        needed = set(TREES) if mode == "screen" else {BASE, choice}
        if choice in BLENDS:
            needed.add("water10_500")
        work = {}
        for k, (width, depth, rounds) in TREES.items():
            if k in needed:
                work.setdefault((width, depth), []).append((rounds, k))
        for (width, depth), trials in work.items():
            m = tree(tr[:, :width], yt, wt, names[:width], depth, max(trials)[0])
            d = xgb.DMatrix(te[:, :width], feature_names=names[:width], nthread=THREADS)
            for rounds, key in trials:
                p = m.predict(d, iteration_range=(0, rounds))
                record(key, p)
                if key == "water10_500":
                    boosted = p
            del m, d
            gc.collect()
        if mode == "screen" or choice == "mlp" or choice in BLENDS:
            mlp = neural(tr, yt, wt, te)
            record("mlp", mlp)
            for key, share in BLENDS.items():
                if mode == "screen" or key == choice:
                    record(key, share * mlp + (1 - share) * boosted)
    return dict(
        year=year,
        group=fold,
        train=int(train.sum()),
        scores=scores,
        seconds=round(monotonic() - start, 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "reference-full", "screen", "confirm"])
    args = parser.parse_args()
    mode = args.mode
    choice = None
    if mode == "confirm":
        choice = json.loads(Path("screen.json").read_text())["choice"]
    data = load(0.10 if mode in ["reference", "screen"] else 1.0)
    rows = []
    for year in range(2008, 2014):
        file = Path(f"{mode}-{year}.json")
        dump(file, evaluate(data, year, mode, choice))
        gc.collect()
        rows.append(json.loads(file.read_text()))
    summary = {
        key: {
            split: {
                metric: float(np.mean([r["scores"][key][split][metric] for r in rows]))
                for metric in ["rmse", "near_rmse", "mae", "bias"]
            }
            for split in ["joint", "known"]
        }
        for key in rows[0]["scores"]
    }
    if mode == "screen":
        choice = min(summary, key=lambda k: summary[k]["joint"]["rmse"])
    dump(mode + ".json", dict(choice=choice, summary=summary, years=rows))
    log("complete", mode, choice)


if __name__ == "__main__":
    main()

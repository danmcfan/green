"""Audit the locked 2014 test with a CPU prediction check and a same-site baseline."""

import hashlib
import json
from pathlib import Path

import numpy as np
from compare import BLENDS, dump, load_network, metrics


def check_weights(report, test, predictions):
    import xgboost as xgb

    for name, expected in report["files"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
    choice = report["choice"]
    estimates = {}
    estimates["mlp"] = load_network("network.npz")(test)
    key = "water10_500" if choice in BLENDS else choice
    files = {"atlas": "green.ubj"}
    if "candidate.ubj" in report["files"]:
        files[key] = "candidate.ubj"
    for label, file in files.items():
        booster = xgb.Booster()
        booster.load_model(file)
        booster.set_param({"device": "cpu"})
        width = booster.num_features()
        assert booster.feature_names == report["features"][:width]
        estimates[label] = booster.inplace_predict(test[:, :width], validate_features=False)
    if choice in BLENDS:
        share = BLENDS[choice]
        estimates[choice] = share * estimates["mlp"] + (1 - share) * estimates[key]
    errors = {}
    for label, p in estimates.items():
        errors[label] = float(np.max(np.abs(p - predictions[label][::1009])))
        assert errors[label] < 1e-5
    return errors


def main():
    report = json.loads(Path("test2014.json").read_text())
    choice = report["choice"]
    predictions = np.load("predictions2014.npz")
    a, b = np.load("rows.npz"), np.load("extra.npz")
    valid = np.load("keep.npz")["keep"]
    n = len(b["sample"])
    obs = np.flatnonzero(b["valid14"])
    sample = obs[::1009]
    x = np.column_stack(
        (b["x14"][:, sample].T, b["topography"][:, sample % n].T, b["water"][:, 72 * n + sample].T)
    )
    audit = dict(samples=len(sample), maximum_difference=check_weights(report, x, predictions))
    y = b["y14"][obs]
    near = np.load("near.npz")["near"][obs % n]
    for label, p in predictions.items():
        for k, v in metrics(y, p, near).items():
            np.testing.assert_allclose(report["scores"][label][k], v, rtol=1e-9)
    # A historical average is meaningful only where earlier natural vegetation was observed.
    history = np.zeros(valid.size, dtype=np.float64)
    history[valid] = a["y"]
    count = valid.reshape(6, -1).sum(axis=0)[obs]
    enough = count >= 3
    climatology = history.reshape(6, -1).sum(axis=0)[obs][enough] / count[enough]
    reference = {
        "prior_mean": climatology,
        **{k: predictions[k][enough] for k in ["atlas", choice]},
    }
    audit["same_site"] = {k: metrics(y[enough], v, near[enough]) for k, v in reference.items()}

    # Compare paired errors, keeping every month in each 200 km block together.
    blocks = np.load("near.npz")["block"]
    ids = blocks[obs % n]
    assert (ids >= 0).all()
    _, ix = np.unique(ids, return_inverse=True)
    counts = np.bincount(ix)
    sums = [
        np.bincount(ix, weights=(predictions[k].astype("d") - y) ** 2) for k in ["atlas", choice]
    ]
    rng = np.random.default_rng(42)
    draws = rng.integers(len(counts), size=(10000, len(counts)))
    gains = 1 - np.sqrt(sums[1][draws].sum(axis=1) / sums[0][draws].sum(axis=1))
    audit["blocks"] = dict(
        n=len(counts),
        improved=int((sums[1] < sums[0]).sum()),
        gain_interval=np.quantile(gains, [0.025, 0.975]).tolist(),
    )
    dump("audit2014.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

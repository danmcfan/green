"""Prepare a compact, ordered training table from a dedicated 2008–13 atlas Store."""

import argparse
from pathlib import Path

import numpy as np

from green.crops import near_farm
from green.grid import spatial_blocks
from green.sources import COVER_CLASSES
from green.store import Store
from green.train import INPUT_LAYERS, assign_folds, build_rows, natural_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    s = Store(args.store)
    if s.years("ndvi") != list(range(2008, 2014)):
        parser.error("Use a 2008–2013 extract with 2007 lead-in weather.")
    if not all(s.from_source(f"ndvi/{year}", "gee-ndvi-mask-v2") for year in s.years("ndvi")):
        parser.error("Refresh the Earth Engine coverage masks before fitting.")
    rows = build_rows(s)
    b = spatial_blocks(s.grid(), 200)
    folds = assign_folds(b.ravel(), 5, 0).reshape(b.shape)
    farm = s.load("land_cover", "cover_class")["cover_class"] == COVER_CLASSES.index("farm")
    adjacent = near_farm(farm, natural_cells(s))
    idx = rows.row, rows.col
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(
        args.out / "rows.npz",
        x=rows.x.T.copy(),
        y=rows.y,
        w=rows.weight.astype("f"),
        year=rows.year.astype("i2"),
        fold=folds[idx].astype("u1"),
        near=adjacent[idx],
        block=b[idx].astype("i4"),
        features=INPUT_LAYERS,
    )
    np.savez(
        args.out / "coordinates.npz",
        row=rows.row.astype("i2"),
        col=rows.col.astype("i2"),
        month=rows.month.astype("u1"),
        blocks=b,
        folds=folds,
    )


if __name__ == "__main__":
    main()

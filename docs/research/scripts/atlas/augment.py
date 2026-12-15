"""Add terrain, water balance and an untouched 2014 test year to a prepared atlas."""

import argparse
import logging
from pathlib import Path

import numpy as np

from green.crops import near_farm
from green.gee import EarthEngineSource, initialize
from green.sources import CLIMATE_LAYERS, COVER_CLASSES, SOIL_LAYERS
from green.store import Store
from green.train import input_stack, natural_cells

WATER = {"soil": 0.1, "def": 0.1, "pdsi": 0.01, "vpd": 0.01}
TERRAIN = ["elevation", "ruggedness"]
YEARS = range(2008, 2015)


def fetch(store):
    import ee

    initialize()
    source = EarthEngineSource(workers=6)
    grid = store.grid()

    # A sentinel survives the NPY export. Keep missing values distinct from real zeros.
    def read(label, image, bands, chunk):
        data = source._fetch(label, image.toFloat().unmask(-9999, False), grid, bands, chunk)
        data[data == -9999] = np.nan
        return data

    if not store.path("additional/terrain").exists():
        elevation = ee.Image("USGS/GMTED2010_FULL").select("mea")
        reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
        image = elevation.reduceResolution(reducer, maxPixels=4096).rename(TERRAIN)
        data = read("terrain", image, TERRAIN, 128)
        store.save("additional/terrain", **dict(zip(TERRAIN, data, strict=True)))

    collection = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE")
    for year in YEARS:
        key = f"additional/{year}"
        if store.path(key).exists():
            continue
        monthly = []
        for month in range(1, 13):
            date = ee.Date.fromYMD(year, month, 1)
            image = collection.filterDate(date, date.advance(1, "month")).first()
            monthly.append(image.select(list(WATER), [f"{k}_{month}" for k in WATER]))
        names = [f"{k}_{month}" for month in range(1, 13) for k in WATER]
        raw = read(f"TerraClimate {year}", ee.Image.cat(monthly), names, 320)
        values = raw.reshape(12, len(WATER), *grid.shape)
        store.save(key, **{k: values[:, i] * WATER[k] for i, k in enumerate(WATER)})

    if not store.path("additional/climate_2014").exists():
        store.save("additional/climate_2014", **source.climate(grid, 2014))
    if not store.path("additional/observed_2014").exists():
        ndvi, _ = source.ndvi(grid, 2014, "modis")
        store.save("additional/observed_2014", ndvi=ndvi)


def assemble(store, run):
    cells = natural_cells(store)
    n = int(cells.sum())
    farm = store.load("land_cover", "cover_class")["cover_class"] == COVER_CLASSES.index("farm")
    adjacent = near_farm(farm, cells)[cells]
    valid = np.concatenate(
        [
            np.isfinite(store.load(f"ndvi/{year}", "ndvi")["ndvi"][:, cells])
            for year in range(2008, 2014)
        ]
    ).ravel()
    # Confirm year, month and pixel order before joining independent sources.
    ids = np.flatnonzero(valid)
    rows, cols = np.nonzero(cells)
    with np.load(run / "coordinates.npz") as coords, np.load(run / "rows.npz") as train:
        assert np.array_equal(train["year"], 2008 + ids // (12 * n))
        assert np.array_equal(coords["month"], ids // n % 12)
        assert np.array_equal(coords["row"], rows[ids % n])
        assert np.array_equal(coords["col"], cols[ids % n])
        assert np.array_equal(train["near"], adjacent[ids % n])
        blocks = coords["blocks"][cells]
        assert np.array_equal(train["block"], blocks[ids % n])

    water = []
    for year in YEARS:
        data = store.load(f"additional/{year}", *WATER)
        water.append(np.stack([data[k][:, cells] for k in WATER]))
    water = np.concatenate(water, axis=1).reshape(len(WATER), -1)
    data = store.load("additional/terrain", *TERRAIN)
    terrain = np.stack([data[k][cells] for k in TERRAIN])
    if not (np.isfinite(water).all() and np.isfinite(terrain).all()):
        raise ValueError("Missing supplemental inputs on the study grid. Check the extracts.")

    def climate(key):
        return {k: v[:, cells] for k, v in store.load(key, *CLIMATE_LAYERS).items()}

    soil = {k: v[cells] for k, v in store.load("soil", *SOIL_LAYERS).items()}
    x = input_stack(soil, climate("additional/climate_2014"), climate("climate/2013"))
    obs = store.load("additional/observed_2014")["ndvi"][:, cells]
    eligible = np.isfinite(obs)
    np.savez_compressed(run / "keep.npz", keep=valid)
    np.savez_compressed(run / "near.npz", near=adjacent, block=blocks)
    np.savez(
        run / "extra.npz",
        water=water,
        topography=terrain,
        x14=x.reshape(-1, x.shape[-1]).T.copy(),
        y14=obs.ravel(),
        valid14=eligible.ravel(),
        sample=np.random.default_rng(42).random(n),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing layers using Earth Engine"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    store = Store(args.store)
    if args.fetch:
        fetch(store)
    assemble(store, args.run)


if __name__ == "__main__":
    main()

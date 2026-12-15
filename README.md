# Oh Green World

**Where is the land greener than its soil and weather would suggest?** Oh Green World compares satellite measurements of vegetation with predictions from a model trained on natural land.

**[Explore the map →](https://green.dannyobrien.dev/)** · Contiguous US · 4 km grid · 72 months (2008–2013) · 24 layers

<a href="https://green.dannyobrien.dev/">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/map.png">
    <img src="docs/images/demo.gif" alt="The US greens up from March to July 2013. The guide switches to rainfall, predicted greenness, the Crop effect and the model’s error near farms.">
  </picture>
</a>

**Try July 2013.** Follow the five steps beside the map or open the **Observed NDVI** menu and choose **Crop effect**. Trace the Great Plains south. Blue patches in eastern South Dakota show farm land greener than predicted. Red patches in central Kansas show the opposite.

## Reading the map

The normalized difference vegetation index (NDVI) measures greenness from satellite imagery. The map subtracts **Predicted NDVI** from **Observed NDVI** for the same place and month.

| Where | Map layer | What the difference tells you |
| --- | --- | --- |
| Natural land | **NDVI residual** | Where the model underestimates or overestimates greenness. |
| Farm land | **Crop effect** | How much greener or browner the land is than the model expects under natural vegetation. |

The Crop effect alone can't establish what farming caused. Select **Check the error** to check the model's accuracy on nearby natural land. Differences smaller than that error are hard to interpret.

Press **Play** to follow the seasons. Select a point to read its approximate value from the most detailed tile. A blank cell means the layer has no value there.

## How it works

1. **Build the grid.** The [Python pipeline](backend/src/green/gee.py) uses Google Earth Engine to align [MODIS Terra](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13A1) observations, [Daymet](https://daymet.ornl.gov/) weather, [OpenLandMap](https://openlandmap.org/) soils and [NLCD](https://www.mrlc.gov/) land cover. The [grid](backend/src/green/grid.py) follows PRISM, with [US Census boundaries](backend/src/green/land.py) defining which cells count as land.
2. **Learn from natural land.** [500 boosted trees in XGBoost](docs/research/atlas-xgboost.md) predict NDVI from soil, weather and time of year. Training uses only cells with at least 75% natural cover. Tests hold out 200 km blocks, whole years, or both. The [error layer](backend/src/green/crops.py) shows each block's largest root mean squared error across those tests.
3. **Fit the map on GitHub Pages.** Switching to [8-bit palette PNGs](backend/src/green/tiles.py) cut six years of tiles from 1.10 GB to [571 MB](https://github.com/danmcfan/green/releases/tag/tiles-2026-10). [React and MapLibre](frontend/src/components/map.tsx) read only the tiles in view from static PMTiles archives. The Python renderer and TypeScript legend share [one set of colors and units](layers.json).

### How accurate are the new maps?

On **2,657,394** qualifying observations from 2013, the new model reduced national root mean squared error **22.8%** compared with the earlier release, from 0.0594 to 0.0459 NDVI. When we also excluded entire regions from training, mean error fell **17.6%**. Both models were scored on the same readings. The new pipeline also fixed missing satellite observations that previously appeared as numbers. The improvement includes both changes. [See the regional tests and the training recipe](docs/research/atlas-xgboost.md).

Select a point on **Observed NDVI** or **Predicted NDVI**, then choose the weather comparison. It shows how green natural vegetation might be if a drier or wetter version of that month recurred. It uses each historical year's entire weather pattern. It cannot forecast next year's rainfall or isolate the effect of precipitation.

### Can the model spot an unusually green July?

An [earlier experiment](docs/research/departure-skill.md) with the previous pipeline used 18.4 million monthly observations on natural land. It compared each July with the average July at the same place in the other five years. Across all twelve months, the model explained **about 12%** of the year-to-year variation. Most of what makes a particular year unusual remains unexplained.

### Would a different model help?

In a [six-year experiment](docs/research/six-year-comparison.md), we combined XGBoost with a neural network and added terrain and water conditions. Compared with the live model, this blend cut error in unfamiliar regions by **9.2%** on a sample of locations and **10.5%** in five completed full-grid tests. The blend remains experimental. [See the individual scores](docs/research/six-year-scores.csv).

## Run locally

Install [uv](https://docs.astral.sh/uv/), [Bun](https://bun.sh/) and [Task](https://taskfile.dev/). From the repository root, run the full pipeline on synthetic data for the Driftless Area. No Earth Engine credentials are needed.

```sh
task setup
task pipeline:fixture
task tiles:local
task dev
```

Open `http://localhost:5173`. Run `task check` for linting, tests and a production build.

[Run with Earth Engine](docs/running-the-pipeline.md) · [Glossary](GLOSSARY.md) · [Design decisions](docs/adr/) · [MIT license](LICENSE)

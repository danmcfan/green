# Oh Green World

**Where is the land greener than its growing conditions would suggest?** Oh Green World compares satellite measurements of vegetation with predictions from a model trained on natural land.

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
2. **Learn from natural land.** A [neural network and 500 boosted trees](docs/research/six-year-comparison.md) each predict NDVI from 31 inputs, including terrain, water conditions, soil, weather and season. The map averages the two estimates. We trained on 16.1 million monthly readings from cells with at least 75% natural cover. The [error layer](backend/src/green/crops.py) shows the largest error near farms in each 200 km block across tests that exclude places, a year or both.
3. **Fit the map on GitHub Pages.** Switching to [8-bit palette PNGs](backend/src/green/tiles.py) cut six years of tiles from 1.10 GB to [571 MB](https://github.com/danmcfan/green/releases/tag/tiles-2026-10). [React and MapLibre](frontend/src/components/map.tsx) read only the tiles in view from static PMTiles archives. The Python renderer and TypeScript legend share [one set of colors and units](layers.json).

### Did the blend improve the maps?

We hid a year and a group of regions, then tested on readings that belonged to both. The blend beat the [previous XGBoost model](docs/research/atlas-xgboost.md) in all six years. Averaged across those tests, root mean squared error fell **10.3%** overall and **11.3%** next to farms.

For a separate check we compared both models with **2,772,654 observations from 2014**. Error fell **10.5%**, from 0.0449 to 0.0401 NDVI. This test used actual 2014 weather. The map covers 2008–2013. [Read the study](docs/research/six-year-comparison.md), [download the scores](docs/research/six-year-scores.csv) or [get the model and tiles](https://github.com/danmcfan/green/releases/tag/tiles-2026-12-blend).

Select a point on **Observed NDVI** or **Predicted NDVI**, then choose the weather comparison. It shows how green natural vegetation might be if a drier or wetter version of that month recurred. It uses each historical year's entire weather pattern. It cannot forecast next year's rainfall or isolate the effect of precipitation.

### Can the model spot an unusually green July?

An [earlier experiment](docs/research/departure-skill.md) with the previous pipeline used 18.4 million monthly observations on natural land. It compared each July with the average July at the same place in the other five years. Across all twelve months, the model explained **about 12%** of the year-to-year variation. Most of what makes a particular year unusual remains unexplained.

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

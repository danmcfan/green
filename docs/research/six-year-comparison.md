# Predicting greenness in unfamiliar places and years

The [live atlas](https://green.dannyobrien.dev/) averages two estimates of natural greenness. One comes from XGBoost with 500 trees and the other from a neural network. Both use the same 31 inputs. The [previous model](atlas-xgboost.md) used XGBoost alone with 25 inputs. All runs below use the same corrected satellite coverage masks.

The blend beat the previous model in **all six year and region tests**. Across 3,172,147 held-out readings, mean error fell **10.3%**. On natural land next to farms it fell **11.3%**. In a separate check using 2014 observations, the blend reduced error **10.5%**.

## What changed in the inputs?

A warm July with 50 mm of rain can follow either a spring drought or weeks of wet weather. How much water the soil can still supply matters. Elevation also changes the temperature and growing conditions plants experience.

We added six inputs from Google Earth Engine. [USGS GMTED2010](https://developers.google.com/earth-engine/datasets/catalog/USGS_GMTED2010_FULL) supplies elevation. We computed its mean and standard deviation within each 4 km cell. [TerraClimate](https://developers.google.com/earth-engine/datasets/catalog/IDAHO_EPSCOR_TERRACLIMATE) supplies monthly soil moisture, climatic water deficit, Palmer drought severity and vapor pressure deficit. The water variables include model estimates. They can add information about conditions over time, but they do not establish what farming caused. A separate mask check found terrain and all 84 months of water inputs available at all 255,947 study cells.

## How we chose a model

We used a seeded 10% sample of **whole locations**. The same 25,415 cells contributed 1,603,813 usable monthly readings across 2008–2013. In each of six fits, we set aside a whole year and a group of 200 km blocks. The training data excluded every row in either set. The hardest test uses the intersection, where both place and year are new.

We ranked models by the average of the six yearly root mean squared errors (RMSE) on that intersection. Each year gets equal weight. All scores below use NDVI units, with lower values indicating a closer match. Near farms means natural land next to farms within that same test. Familiar regions are the remaining blocks in the excluded year.

| Model on the 10% sample | New regions | Near farms | Familiar regions |
| --- | ---: | ---: | ---: |
| Earlier estimator | 0.058907 | 0.064233 | 0.053703 |
| Previous XGBoost | 0.053402 | 0.058527 | 0.041387 |
| XGBoost + terrain | 0.051339 | 0.055288 | 0.039649 |
| All inputs, depth 8, 250 trees | 0.051995 | 0.056207 | 0.044617 |
| All inputs, depth 8, 500 trees | 0.050900 | 0.054982 | 0.042054 |
| All inputs, depth 8, 750 trees | 0.050456 | 0.054466 | 0.040583 |
| All inputs, depth 10, 250 trees | 0.051042 | 0.054781 | 0.041264 |
| All inputs, depth 10, 500 trees | 0.050467 | 0.054056 | 0.039089 |
| All inputs, depth 10, 750 trees | 0.050268 | 0.053709 | 0.037947 |
| Neural network | 0.049574 | 0.053368 | 0.045035 |
| 75% trees + 25% network | 0.049091 | 0.052683 | 0.039355 |
| 50% trees + 50% network | 0.048470 | 0.052099 | 0.040487 |

The 50/50 blend beat the previous model on new regions in all six sample splits. In familiar regions, a 750-tree XGBoost with all inputs did better. We fixed the choice of the blend before the full-grid run and the separate 2014 check. We used the 500-tree, depth-10 model with 31 inputs for both blends. The neural network supplies 25% or 50% of the predicted value.

## What happened at full scale?

We repeated the six splits using **16,141,580** eligible observations. These results test whether gains survive a tenfold increase in training data. The sampled locations are part of the full grid, so this step reuses some of the observations used for selection.

| Held-out year | Excluded group | Test readings | Earlier estimator | Previous XGBoost | 50/50 blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2008 | 0 | 466,736 | 0.061115 | 0.051729 | 0.044240 |
| 2009 | 1 | 563,974 | 0.057572 | 0.049965 | 0.044191 |
| 2010 | 2 | 504,954 | 0.058311 | 0.051703 | 0.047415 |
| 2011 | 3 | 552,924 | 0.057899 | 0.050297 | 0.045218 |
| 2012 | 4 | 609,097 | 0.057816 | 0.052164 | 0.048043 |
| 2013 | 0 | 474,462 | 0.060493 | 0.051919 | 0.047042 |

| Model on the full grid | New regions | Near farms | Familiar regions |
| --- | ---: | ---: | ---: |
| Earlier estimator | 0.058867 | 0.062975 | 0.054785 |
| Previous XGBoost | 0.051296 | 0.055270 | 0.044681 |
| All inputs, depth 10, 500 trees | 0.048389 | 0.052057 | 0.041800 |
| Neural network | 0.047117 | 0.049791 | 0.042555 |
| 50% trees + 50% network | 0.046025 | 0.049000 | 0.040611 |

On the corrected data, XGBoost cut average error in new regions by 12.9% compared with the earlier estimator. Adding the terrain and water inputs to those 500 trees reduced error by another 5.7%. Averaging their predictions with the neural network’s reduced it a further 4.9%.

The six tests rotate through five block groups, with group 0 used twice. The table covers six of the 30 possible year and group combinations. Each fit can use years later than the test year. It measures spatial transfer and year-to-year generalization in a reconstruction. A future forecast would have to use information available before the date being predicted.

## A new year after training

We fit the selected blend on 2008–2013, then scored it alongside the [previous release’s saved model](https://github.com/danmcfan/green/releases/tag/tiles-2026-12-xgb) on **2,772,654** valid observations from 2014. We used the weather that actually occurred in 2014. We never used 2014 prediction errors to choose the settings.

| 2014 model | RMSE | RMSE near farms | Mean absolute error |
| --- | ---: | ---: | ---: |
| Previous XGBoost | 0.044852 | 0.048531 | 0.032923 |
| All inputs, depth 10, 500 trees | 0.041807 | 0.045445 | 0.030750 |
| Neural network | 0.041349 | 0.043860 | 0.031180 |
| 50% trees + 50% network | 0.040121 | 0.043100 | 0.029819 |

Compared with the previous XGBoost model, the blend's error was **10.5% lower**. It had lower error in all 12 months and 215 of 248 blocks. In 10,000 paired resamples of the 200 km blocks, the middle 95% of relative improvements ran from 9.5% to 11.6%. We kept all observations in a block together. This estimates variation across locations for this one year.

At 2,675,355 readings, there were at least three earlier observations for the same month and location. A simple average of those earlier values scored 0.042797 RMSE. On the same subset, the previous XGBoost model scored 0.044436 and the blend scored 0.039735. The simple average had slightly lower mean absolute error than the blend (0.029032 versus 0.029564). RMSE gives large misses more weight. This baseline needs the history of natural vegetation at that location. On a farm, the satellite history generally shows the crops grown there.

A new Earth Engine export with explicit missing values matched the 2014 test mask and readings. Running the saved weights locally on 2,748 test inputs reproduced Colab's predictions within 0.0000018 NDVI. That last comparison checks portability only.

## How to read the regional error map

The published blend uses all eligible 2008–2013 observations. Differences between satellite readings and the fitted map are in-sample residuals. The error layer uses separate predictions on withheld observations.

For every 200 km block we score natural land adjacent to farms. We take the highest RMSE from three checks.

- **Place.** Fit on 2008–2012 outside one group of blocks and score 2008–2012 inside it.
- **Place and year.** Use that same fit on 2013 inside the excluded group.
- **Year.** Fit on all six years and score 2014, using the weather that actually occurred.

We repeated the first two checks across all five groups. The six-year comparison above uses just one group per year, so its 2013 row covers group 0. The map also includes the other four groups. The water data are missing in 180 land cells outside the natural and farm samples. Those cells have no predictions.

### Regional check for 2013

Together the five excluded groups cover all 2,657,394 eligible readings in 2013. Each row compares models trained without the indicated group and without 2013. The mean gives each group equal weight.

| Group | Readings | Previous RMSE | Blend RMSE | Previous near farms | Blend near farms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 474,462 | 0.051919 | 0.047042 | 0.056328 | 0.050149 |
| 1 | 555,202 | 0.049962 | 0.045191 | 0.055960 | 0.049969 |
| 2 | 503,851 | 0.050142 | 0.045859 | 0.053198 | 0.047348 |
| 3 | 557,939 | 0.052456 | 0.047424 | 0.057087 | 0.052649 |
| 4 | 565,940 | 0.049996 | 0.045967 | 0.052343 | 0.047560 |
| **Mean** | | 0.050895 | 0.046296 | 0.054983 | 0.049535 |

## Reproduce the comparison

[Download the scores](six-year-scores.csv) for each model, year, test population and sample size. Bias is prediction minus observation. The model identifiers correspond to [compare.py](scripts/atlas/compare.py). The region test is labeled `joint`, the rest of the held-out year is `known`, and the final check is `later`.

Start with the [atlas preparation steps](atlas-xgboost.md#reproduce-the-maps) through preparation of the ordered training table. Download the [previous booster](https://github.com/danmcfan/green/releases/download/tiles-2026-12-xgb/green.ubj) to the run directory for the baseline. Keep 2014 separate from the training store's six NDVI years. From the repository root run the following commands.

```sh
cd backend
scripts=../docs/research/scripts/atlas
run_dir=../models/atlas
uv run --env-file ../.env python "$scripts/augment.py" ../data/atlas/conus "$run_dir" --fetch
```

Omit `--fetch` to reuse the local extracts. The [assembly script](scripts/atlas/augment.py) checks cell order, dates, block IDs and farm adjacency before joining the tables. Transfer only the generated arrays, booster and scripts to the training machine. Earth Engine credentials stay on the extraction machine.

Run [compare.py](scripts/atlas/compare.py) in a directory containing `rows.npz`, `keep.npz`, `near.npz`, `extra.npz` and `green.ubj`. The two reference runs used scikit-learn 1.9.1 on CPU. The GPU runs used a Colab T4, XGBoost 3.4.1, PyTorch 2.14.1 and NumPy 2.4.6. GPU implementations can give slightly different numbers across runs.

```sh
python compare.py reference
python compare.py reference-full
python compare.py screen
python compare.py confirm
python finalize.py later
python check_2014.py
python finalize.py regions
```

Each stage writes scores to JSON. [finalize.py](scripts/atlas/finalize.py) saves predictions and fitted weights. The last command fits one model per excluded group for the error layer. The [audit script](scripts/atlas/check_2014.py) checks the weight digests, reruns predictions on CPU, recomputes the test errors and compares the models with the historical average.

The earlier estimator uses 100 histogram boosting iterations at most, with scikit-learn defaults and seed 0. XGBoost uses a learning rate of 0.05, minimum child weight 100 and 85% row and column sampling. Each depth uses one boosting path with checkpoints at 250, 500 and 750 trees. The neural network learns from inputs and targets standardized on the training split. Its three hidden layers have 192, 128 and 64 units, SiLU activations and 8% dropout after the first two layers. AdamW runs for 28 epochs with batches of 8,192 and a cosine learning-rate schedule. All fits weight readings by satellite quality. Test scores count every eligible reading equally.

## Rebuild the maps

Copy the generated files back into the prepared run directory alongside `rows.npz` and `coordinates.npz`. From `backend/`, run the following commands in the same shell as the extract.

```sh
uv run --with xgboost==3.4.1 python "$scripts/apply_blend.py" ../data/atlas/conus "$run_dir"
uv run green tiles --region conus --data-dir ../data/atlas --tiles-dir ../tiles/atlas
```

The [release](https://github.com/danmcfan/green/releases/tag/tiles-2026-12-blend) contains the 805 PMTiles archives and a [model bundle](https://github.com/danmcfan/green/releases/download/tiles-2026-12-blend/green-blend.zip). Its SHA-256 is `c948453c3a31f322a5c1c794c9a8aa00e6902b1d605dd2211d84f31bb6c41b2c`. The bundle contains the tree model, neural network parameters and scaling statistics, feature order, evaluation scores and weight digests. The [CPU prediction code](scripts/atlas/apply_blend.py) can use the extracted weights with XGBoost and NumPy. Reconstructing the regional error layer additionally requires the held-out prediction arrays from the validation runs.

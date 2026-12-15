# Predicting greenness in unfamiliar places and years

The [live atlas](https://green.dannyobrien.dev/) uses XGBoost with 500 trees and 25 inputs. We compared it with the earlier scikit-learn estimator, trees trained with extra terrain and water data, a neural network and two blends. All use the same [corrected satellite coverage masks](atlas-xgboost.md).

**A 50/50 blend of XGBoost and a neural network reduced mean error in unfamiliar regions by 9.2% across the six-year sample.** It beat live XGBoost in every sample split. With all cells included, it reduced mean error by **10.5%** on the five completed splits, and by **11.4%** next to farms. The live maps still use XGBoost.

The full-grid comparison stopped after the 2012 holdout. The 2013 holdout for the blend and the separate 2014 check remain unscored at full scale. These are model selection results. They do not establish that the blend is best for future years.

## What changed in the inputs?

A July with 50 mm of rain can follow either a spring drought or weeks of wet weather. How much water the soil can still supply matters. Elevation also changes the temperature and growing conditions plants experience.

We added six inputs from Google Earth Engine. [USGS GMTED2010](https://developers.google.com/earth-engine/datasets/catalog/USGS_GMTED2010_FULL) supplies elevation. We computed its mean and standard deviation within each 4 km cell. [TerraClimate](https://developers.google.com/earth-engine/datasets/catalog/IDAHO_EPSCOR_TERRACLIMATE) supplies monthly soil moisture, climatic water deficit, Palmer drought severity and vapor pressure deficit. The water variables include model estimates. They can add information about conditions over time, but they do not establish what farming caused. A separate mask check found terrain and all 84 months of water inputs available at all 255,947 study cells.

## How we chose a model

We used a seeded 10% sample of **whole locations**. The same 25,415 cells contributed 1,603,813 usable monthly readings across 2008–2013. In each of six fits, we set aside a whole year and a group of 200 km blocks. The training data excluded every row in either set. The hardest test uses the intersection, where both place and year are new.

We ranked models by the average of the six yearly root mean squared errors (RMSE) on that intersection. Each year gets equal weight. All scores below use NDVI units, with lower values indicating a closer match. Near farms means natural land next to farms within that same test. Familiar regions are the remaining blocks in the excluded year.

| Model on the 10% sample | New regions | Near farms | Familiar regions |
| --- | ---: | ---: | ---: |
| Earlier estimator | 0.058907 | 0.064233 | 0.053703 |
| Live XGBoost | 0.053402 | 0.058527 | 0.041387 |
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

The 50/50 blend beat the live model in all six sample splits on new regions. In familiar regions, a 750-tree XGBoost with all inputs did better. We fixed the choice of the blend before the full-grid run. We used the 500-tree, depth-10 model with 31 inputs for both blends. The neural network supplies 25% or 50% of the predicted value.

## What happened at full scale?

We completed five of the six planned comparisons using **16,141,580** eligible observations. These results test whether gains survive a tenfold increase in training data. The sampled locations are part of the full grid, so this step reuses some of the observations used for selection.

| Held-out year | Excluded group | Test readings | Earlier estimator | Live XGBoost | 50/50 blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2008 | 0 | 466,736 | 0.061115 | 0.051729 | 0.044240 |
| 2009 | 1 | 563,974 | 0.057572 | 0.049965 | 0.044191 |
| 2010 | 2 | 504,954 | 0.058311 | 0.051703 | 0.047415 |
| 2011 | 3 | 552,924 | 0.057899 | 0.050297 | 0.045218 |
| 2012 | 4 | 609,097 | 0.057816 | 0.052164 | 0.048043 |

| Model on the full grid | New regions | Near farms | Familiar regions |
| --- | ---: | ---: | ---: |
| Earlier estimator | 0.058542 | 0.062467 | 0.054743 |
| Live XGBoost | 0.051172 | 0.055059 | 0.044544 |
| All inputs, depth 10, 500 trees | 0.048248 | 0.051691 | 0.041621 |
| Neural network | 0.046865 | 0.049761 | 0.042325 |
| 50% trees + 50% network | 0.045821 | 0.048770 | 0.040379 |

The five tests cover 2,697,685 observations, including 262,121 near farms. On the same cleaned data, live XGBoost cut mean error by 12.6% over the earlier estimator in new regions. Adding terrain and water inputs to XGBoost reduced it another 5.7%. The blend improved on the richer tree model by 5.0%.

The sample rotates through all five block groups and uses group 0 twice. The full-grid table covers five of the 30 possible year and group combinations. Each fit can use years later than the test year. It measures spatial transfer and year-to-year generalization in a reconstruction. A future forecast would have to use information available before the date being predicted.

## Reproduce the comparison

[Download the scores](six-year-scores.csv) for each model, year, test population and sample size. Bias is prediction minus observation. The model identifiers correspond to [compare.py](scripts/atlas/compare.py). The region test is labeled `joint`, the rest of the held-out year is `known`, and group 0 is repeated for the 2013 sample.

Start with the [atlas preparation steps](atlas-xgboost.md#reproduce-the-maps). Keep 2014 separate from the training store's six NDVI years. From the repository root run the following commands.

```sh
cd backend
scripts=../docs/research/scripts/atlas
run_dir=../models/atlas
uv run --env-file ../.env python "$scripts/augment.py" ../data/atlas/conus "$run_dir" --fetch
```

Omit `--fetch` to reuse the local extracts. The [assembly script](scripts/atlas/augment.py) checks cell order, dates, block IDs and farm adjacency before joining the tables. Transfer only the generated arrays and scripts to the training machine. Earth Engine credentials stay on the extraction machine.

Run [compare.py](scripts/atlas/compare.py) in a directory containing `rows.npz`, `keep.npz` and `extra.npz`. The two reference runs used scikit-learn 1.9.1 on CPU. The GPU runs used a Colab T4, XGBoost 3.4.1, PyTorch 2.14.1 and NumPy 2.4.6. GPU implementations can give slightly different numbers across runs.

```sh
python compare.py reference
python compare.py reference-full
python compare.py screen
python compare.py confirm
```

Each stage writes scores to JSON. The `confirm` command runs all six comparisons. Only the first five are included here. We prepared 2014 inputs separately and verified all 2,772,654 eligible satellite readings against an independent Earth Engine export. No 2014 scores informed the model choice.

The earlier estimator uses 100 histogram boosting iterations at most, with scikit-learn defaults and seed 0. XGBoost uses a learning rate of 0.05, minimum child weight 100 and 85% row and column sampling. Each depth uses one boosting path with checkpoints at 250, 500 and 750 trees. The neural network learns from inputs and targets standardized on the training split. Its three hidden layers have 192, 128 and 64 units, SiLU activations and 8% dropout after the first two layers. AdamW runs for 28 epochs with batches of 8,192 and a cosine learning-rate schedule. All fits weight readings by satellite quality. Test scores count every eligible reading equally.

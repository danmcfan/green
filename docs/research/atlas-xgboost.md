# Predicting natural greenness with XGBoost

The [XGBoost release](https://github.com/danmcfan/green/releases/tag/tiles-2026-12-xgb) uses 500 boosted trees. It covers the same 4 km cells and 72 months as the previous release. The website serves raster tiles. The Python pipeline makes the predictions before publication.

## Which readings count?

The monthly MODIS composite must have a usable observation for at least half of a cell’s fine pixels. We discovered that an Earth Engine mask can be lost in the NPY export. Some missing readings had become zero and some retained a numeric value. Checking for zero would discard genuine observations and miss other gaps.

We reconstructed the monthly coverage masks from the original MODIS dates, QA bands and availability. For three 64 × 64 test areas in 2013 the counts of masked cell-months matched a direct export with an explicit missing value. We applied the mask to the satellite readings, residuals, farm comparisons and evaluation rows. Future extractions [encode missing values explicitly](../../backend/src/green/gee.py) and use a new cache identifier. The new training table has **16,141,580** eligible rows out of the previous 18,428,184. The model can still estimate natural greenness when satellite data are missing.

## Did predictions improve?

We scored the previous release’s saved, withheld predictions and new out-of-sample predictions against the same 2,657,394 valid readings from 2013. Error is root mean squared error in NDVI units. Smaller values mean smaller misses. The reported gains include changes to training data and to the estimator. A controlled architecture comparison must train both on the same cleaned inputs.

| Held out from fitting | Previous release | XGBoost | Error reduction |
| --- | ---: | ---: | ---: |
| 2013, familiar places | 0.059405 | 0.045871 | 22.8% |
| 2013, unseen regions | 0.061746 | 0.050895 | 17.6% |
| 2013, unseen regions near farms | 0.065217 | 0.054983 | 15.7% |

The following regional scores use only observations inside each held-out group.

| Group | Valid readings | Previous RMSE | XGBoost RMSE |
| --- | ---: | ---: | ---: |
| 0 | 474,462 | 0.063389 | 0.051919 |
| 1 | 555,202 | 0.060458 | 0.049962 |
| 2 | 503,851 | 0.060125 | 0.050142 |
| 3 | 557,939 | 0.065416 | 0.052456 |
| 4 | 565,940 | 0.059344 | 0.049996 |

For the regional test, 200 km blocks are assigned to five groups with seed 0. We remove one group and all of 2013 from training, score 2013 inside the excluded group, and give each group equal weight. For the spatial-only test we use the same fits on the excluded group's 2008–2012 readings. The error layer takes the largest of the temporal, spatial and combined RMSE for each block on natural cells next to farms. This describes errors near farms. It cannot establish what farming caused.

The initial screen used the 2012 observations of group 0 to choose among three tree configurations with 100, 300 and 500 rounds each. It used the earlier extracts. We retained the winning settings and refit after repairing coverage. The selected depth was 10, with learning rate 0.05, minimum child weight 100 and 85% sampling of rows and columns. The score above covers one held-out year. The production fit uses all six years, so residuals in the interactive atlas are in-sample differences.

## How well do the gains hold up?

The [six-year study](six-year-comparison.md) compares both estimators on the same corrected inputs. It also tests terrain, water conditions and a neural network. The [current atlas](https://green.dannyobrien.dev/) uses the blend evaluated in that study. This document describes the previous release.

## Reproduce the maps

Use a dedicated store and output directory. [Set up Earth Engine](../running-the-pipeline.md) for the extract only. The weather lead-in year is automatic. From the repository root run these commands.

```sh
cd backend
run_dir=../models/atlas
store_dir=../data/atlas/conus
scripts=../docs/research/scripts/atlas
uv run --env-file ../.env green extract --region conus --start 2008 --end 2013 --data-dir ../data/atlas
uv run python "$scripts/prepare.py" "$store_dir" "$run_dir"
```

On the training machine, put the generated training table `rows.npz` and [fit.py](scripts/atlas/fit.py) in the same directory. Run the following command in that directory with XGBoost 3.4.1 and NumPy. CUDA was used for publication. CPU histograms can give slightly different trees.

```sh
python fit.py --fit --device cuda --threads 6
```

Copy the resulting booster, sample predictions and held-out prediction arrays back to the run directory alongside `coordinates.npz` and `rows.npz`. Run the following commands from `backend/` in the same shell as the extract. The [application script](scripts/atlas/apply_model.py) checks feature order and a fixed sample of predictions before generating the maps.

```sh
uv run --with xgboost==3.4.1 python "$scripts/apply_model.py" "$store_dir" "$run_dir"
uv run green tiles --region conus --data-dir ../data/atlas --tiles-dir ../tiles/atlas
```

The [published booster](https://github.com/danmcfan/green/releases/download/tiles-2026-12-xgb/green.ubj) has SHA-256 `d8ba0260d7cef0b70e781ec63ebfcd1c5d5c7285054af029c4b25ab1bc06ca83`. A reproducibility check on 1,614 inputs gave a maximum difference of 0.00000114 NDVI between Colab and local CPU predictions. This checks portability only.

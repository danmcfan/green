# Does a larger model predict greenness better?

Tripling the number of trees reduced the mean error by **1.6%** in a small test on the contiguous US. All five groups of places improved, though one barely changed. The experiment used a single held-out year. Before publishing new predictions, repeat it across more years and on the full set of cells.

## What changed

The [comparison script](scripts/model_capacity.py) fits the same scikit-learn histogram gradient boosting model as the [pipeline](../../backend/src/green/train.py). Only the tree limit changes. Both models reached their limits on every fold.

We drew a fixed 1% sample of natural Land cells (seed 0) and kept all their usable months from 2008 through 2013, giving 182,016 rows. We grouped 200 km spatial blocks into five folds. Each fit excluded 2013 and one entire fold, then predicted 2013 for that fold. The score is the root mean squared error of Predicted NDVI on these unseen places in that unseen year. Lower is better.

| Held-out fold | 100 trees | 300 trees |
| --- | ---: | ---: |
| 0 | 0.095019 | 0.092074 |
| 1 | 0.086018 | 0.084651 |
| 2 | 0.089196 | 0.089043 |
| 3 | 0.089754 | 0.088157 |
| 4 | 0.087812 | 0.086830 |
| **Mean** | **0.089560** | **0.088151** |

The 0.001409 NDVI improvement measures the overall level of greenness. Predicting [unusual departures from a typical month](departure-skill.md) is a separate task. Neither score establishes a causal effect of farming.

## Reproduce the comparison

Use the cached 2008–2013 US extracts, including climate for 2007. From the repository root run the following commands. The script reads local files and leaves saved models and tiles untouched.

```sh
cd backend
uv run python ../docs/research/scripts/model_capacity.py --data ../data/conus --cell-fraction 0.01
```

For a full-data run, change the fraction to `1`. The original 18,428,184 rows have 25 float32 inputs each. Those inputs alone occupy 1.72 GiB before making training splits, scaling data and fitting trees. Choose a runtime with enough host memory. The existing estimator uses [CPU parallelism](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting). A [GPU implementation such as XGBoost](https://xgboost.readthedocs.io/en/stable/gpu/) would be a separate experiment. Keep the same cells, folds and years for a fair comparison.

## Local performance check

On a 16 GB Apple M4, we ran `build_rows(store, cell_fraction=0.01, seed=0)` against the cached US extracts in fresh processes before and after the pipeline changes. The baseline was `d3d75b0`. The median of three runs dropped from **18.4 to 6.2 seconds**. Median peak process memory dropped from **3,319 to 578 MiB**. All seven output arrays matched byte for byte, including the coordinates and quality weights.

Those timings cover preparing rows for the sample. Training and Earth Engine downloads are separate costs. A full run keeps far more rows and will use more memory.

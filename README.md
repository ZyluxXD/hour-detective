# Haggle: Hour Detective

___
Submission for week 1 of [Haggle](https://haggle.hackclub.com/), by [Hack Club](https://hackclub.com/)!

Predicts how many hours a given project took, based on the training data provided.

## What the model does

1. **Trees:** XGBoost and LightGBM, trained with 3 seeds each on `log1p(hours)`, using the 69 columns from `train.csv`
   and an additional 14 derived ones
2. **Kumo:** [Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) Large, a pretrained model by NVIDIA. It uses
   in-context learning based on the training set and predicts the test rows from them. It gets the
   69 columns, with two additional derived features: how many projects share the exact same git stats, and how many
   share the exact same
   code stats
3. **Causilo:** [Causilo 1.5](https://huggingface.co/nums-ai/causilo-1.5) Regressor, a pretrained model by Nums AI.
   Like Kumo, it learns in context from the training set, and it gets the same 71 columns Kumo does
4. **Blend:** 0.10 × trees + 0.40 × Kumo + 0.50 × Causilo in log space. Both models' weights are stored as float16
   so the repo fits under 1 GB, and turned back into float32 when they load (this changes the CV score by less
   than 0.0001)
5. **Repo twins:** some projects share a repo with other projects (they have the exact same git and code stats) without
   being
   exact copies, like for example teammates shipping the same repo. Kumo and Causilo copy those twins' hours too much,
   so when a
   test project has 1 to 5 twins in the training set, its blended prediction gets pushed 35% of the way away from
   the twins' average log hours, by 0.15 log hours at most. This only applies when the full blend runs.
6. **Duplicates:** about 2% of projects are exact copies of a training project in every column except `load_time_ms`.
   For those, the prediction is replaced with the average log hours of the matching training projects, since copies
   took almost the same time. The result is then converted back with `expm1` and clipped
7. **Fallback:** Causilo and then Kumo each run in their own process with a time limit, and Causilo's limit always
   leaves enough time for Kumo. If one of them crashes, runs out of memory or takes too long, the blend uses the ones
   that worked (0.15 trees + 0.85 Causilo, or 0.20 trees + 0.80 Kumo). If both fail, the trees-only predictions are
   kept, so there's always a valid `predictions.csv`

## How it performs

These results were repeated three times with stratified 5-fold cross-validation. These were done with the train.csv
available, so it only shows the improvement between revisions based on the training data provided.

| Version                                                       | RMSLE     |
|---------------------------------------------------------------|-----------|
| Always guessing the average                                   | 0.962     |
| XGBoost alone                                                 | 0.660     |
| + derived features                                            | 0.657     |
| + LightGBM, 3 seeds each                                      | 0.655     |
| + Kumo Large, blended 0.20 trees / 0.80 Kumo                  | 0.642     |
| + the two count columns for Kumo                              | 0.641     |
| + Causilo 1.5, blended 0.10 trees / 0.40 Kumo / 0.50 Causilo  | 0.639     |
| + pushing repo twins away from their training twins (current) | **0.638** |

The chart is from one 5-fold run, with the trees alone next to the three-way blend (without the repo twins step,
which only changes about 2% of projects).

![I see you are reading this alt text. Well if you must know, this image is a chart. Shocking, right? Guess what its about! Thats right, it shows you the predicted vs actual hours, and error by project length, with and without Kumo and Causilo!](assets/cv_plot.png)

## How to use

1. Clone this repo (the files are about 940 MB, mostly the Kumo and Causilo weights in `weights/large/` and
   `weights/causilo/`)
2. Place both `train.csv` and `test.csv` in the repo folder, next to `predict.py`
3. Install requirements: `pip install -r requirements.txt` (this gets the CPU-only version of PyTorch)
4. Run: `python3 predict.py` (about 3 to 5 minutes on 2 CPUs, no GPU needed)
5. Collect results in the newly created `predictions.csv` file

To rebuild the chart, run `python3 tools/plot.py` (about 4 minutes, because it runs Kumo and Causilo on every fold).

## Credits

- Kumo-Tabular weights by NVIDIA, under the OpenMDW-1.1 license (see `weights/large/NOTICE` and
  `weights/large/LICENSE`).
- Causilo 1.5 Regressor weights by Nums AI Inc., under the Nums AI Model License, which only allows non-commercial
  use like research and evaluation (see `weights/causilo/NOTICE` and `weights/causilo/LICENSE`).

___


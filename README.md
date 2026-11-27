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
3. **Blend:** 0.20 × trees + 0.80 × Kumo in log space
4. **Duplicates:** about 2% of projects are exact copies of a training project in every column except `load_time_ms`.
   For those, the prediction is replaced with the average log hours of the matching training projects, since copies
   took almost the same time. The result is then converted back with `expm1` and clipped
5. **Fallback:** Kumo runs in its own process with a time limit. If it crashes, runs out of memory or takes too long,
   the trees-only predictions are kept, so there's always a valid `predictions.csv`

## How it performs

These results were repeated three times with stratified 5-fold cross-validation. These were done with the train.csv
available, so it only shows the improvement between revisions based on the training data provided.

| Version                                      | RMSLE     |
|----------------------------------------------|-----------|
| Always guessing the average                  | 0.962     |
| XGBoost alone                                | 0.660     |
| + derived features                           | 0.657     |
| + LightGBM, 3 seeds each                     | 0.655     |
| + Kumo Large, blended 0.20 trees / 0.80 Kumo | 0.642     |
| + the two count columns for Kumo (current)   | **0.641** |

The chart is from one 5-fold run, with the trees alone next to the current blend.

![I see you are reading this alt text. Well if you must know, this image is a chart. Shocking, right? Guess what its about! Thats right, it shows you the predicted vs actual hours, and error by project length, with and without Kumo!](assets/cv_plot.png)

## How to use

1. Clone this repo (it's about 1.1 GB, mostly the Kumo weights in `weights/large/`)
2. Place both `train.csv` and `test.csv` in the repo folder, next to `predict.py`
3. Install requirements: `pip install -r requirements.txt` (this gets the CPU-only version of PyTorch)
4. Run: `python3 predict.py` (about 2 minutes on 2 CPUs, no GPU needed)
5. Collect results in the newly created `predictions.csv` file

To rebuild the chart, run `python3 tools/plot.py` (about 3 minutes, because it runs Kumo on every fold).

## Credits

- Kumo-Tabular weights by NVIDIA, under the OpenMDW-1.1 license (see `weights/large/NOTICE` and
  `weights/large/LICENSE`).

___


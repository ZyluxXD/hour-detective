# Haggle: Hour Detective

___
Submission for week 1 of [Haggle](https://haggle.hackclub.com/), by [Hack Club](https://hackclub.com/)!

Predicts how many hours a given project took, based on the training data provided.

## What the model does

1. **Features:** the 69 columns from `train.csv`, and an additional 14 derived ones.
2. **Models:** Two tree models, XGBoost and LightGBM, trained with 3 seeds on `log1p(hours)`
3. **Blend:** an average of the two in log space, which is then converted back with `expm1` and clipped

## How it performs

These results were repeated three times with stratified 5-fold cross-validation. These were done with the train.csv
available, so it only shows the improvement between revisions based on the training data provided.

| Version                            | RMSLE     |
|------------------------------------|-----------|
| Always guessing the average        | 0.962     |
| XGBoost alone                      | 0.660     |
| + derived features                 | 0.657     |
| + LightGBM, 3 seeds each (current) | **0.655** |

![I see you are reading this alt text. Well if you must know, this image is a chart. Shocking, right? Guess what its about! Thats right, it shows you the predicted vs actual hours, and error by project length!](cv_plot.png)

## How to use

1. Clone this repo
2. Place both `train.csv` and `test.csv` in the repo folder, next to `predict.py`
3. Install requirements: `pip install -r requirements.txt`
4. Run: `python3 predict.py`
5. Collect results in the newly created `predictions.csv` file

___


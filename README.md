# Haggle: Hour Detective

___
Submission for week 1 of [Haggle](https://haggle.hackclub.com/), by [Hack Club](https://hackclub.com/)!

Predicts how many hours a given project took, based on the training data provided.

## What the model does

An XGBoost Regressor trained on `log1p(hours)`, and predictions converted back with `expm1` and capped at 140.7

Checked with 5-fold CV: RMSLE 0.662, vs 0.962 for always guessing the average

![Plot of predictions](cv_plot.png)

## How to use

1. Clone this repo
2. Place both `train.csv` and `test.csv` in the repo folder, next to `predict.py`
3. Install requirements: `pip install -r requirements.txt`
4. Run: `python3 predict.py`
5. Collect results in the newly created `predictions.csv` file

___


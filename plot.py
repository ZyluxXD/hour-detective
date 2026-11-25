import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from xgboost import XGBRegressor

from validate import prepare, cv_score

df = pd.read_csv("train.csv")
X, Y = prepare(df)


def build_model():
    return XGBRegressor(
        n_estimators=700, learning_rate=0.02, max_depth=6,
        min_child_weight=5, reg_lambda=5,
        colsample_bytree=0.5, subsample=0.8,
        tree_method="hist", enable_categorical=True,
        n_jobs=2, random_state=0,
    )


score, preds = cv_score(build_model, X, Y)
actual = np.expm1(Y)

plt.figure(figsize=(7, 7))
plt.scatter(actual, preds, s=6, alpha=0.4)
plt.plot([0.1, 140.7], [0.1, 140.7], "r--")
plt.xscale("log")
plt.yscale("log")  # log axes, since RMSLE is about ratios
plt.xlabel("Actual hours");
plt.ylabel("Predicted hours")
plt.title(f"5-fold CV (RMSLE {score:.3f})")
plt.savefig("cv_plot.png", dpi=150, bbox_inches="tight")

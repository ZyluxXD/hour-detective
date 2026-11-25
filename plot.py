import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from lightgbm import LGBMRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from validate import prepare

# chart colors
BLUE = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

# load train.csv and prepare it
df = pd.read_csv("train.csv")
X, Y = prepare(df)
bands = pd.qcut(Y, 10, labels=False)

# out-of-fold predictions of the model blend, 5 folds
# TODO: shift model creation into a function somewhere so I don't have to copy them around
oof = np.zeros(len(X))
for train_idx, val_idx in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, bands):
    x_tr, y_tr, x_val = X.iloc[train_idx], Y.iloc[train_idx], X.iloc[val_idx]
    preds = []
    for seed in [0, 1, 2]:
        xgb = XGBRegressor(n_estimators=540, learning_rate=0.02, max_depth=6, min_child_weight=5, reg_lambda=5,
                           colsample_bytree=0.5, subsample=0.8, tree_method="hist", enable_categorical=True,
                           n_jobs=2, random_state=seed)
        lgb = LGBMRegressor(n_estimators=450, learning_rate=0.02, num_leaves=31, min_child_samples=50, reg_lambda=10,
                            colsample_bytree=0.5, subsample=0.8, subsample_freq=1, n_jobs=2, random_state=seed,
                            verbose=-1)
        preds.append(xgb.fit(x_tr, y_tr).predict(x_val))
        preds.append(lgb.fit(x_tr, y_tr).predict(x_val))
    oof[val_idx] = np.mean(preds, axis=0)

# get the predictions and score
actual = np.expm1(Y).values
pred = np.clip(np.expm1(oof), 0.1, 140.7)
score = root_mean_squared_log_error(actual, pred)

# median prediction for each band of actual hours
edges = np.geomspace(0.1, 140.7, 13)
mids, medians = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    inside = (actual >= lo) & (actual < hi)
    if inside.sum() >= 20:
        mids.append(np.sqrt(lo * hi))
        medians.append(np.median(pred[inside]))

# error per project length
names = ["< 10 h", "10–30 h", "30–100 h", "100+ h"]
group = pd.cut(actual, [0, 10, 30, 100, np.inf], right=False, labels=names)
errors = [root_mean_squared_log_error(actual[group == n], pred[group == n]) for n in names]
counts = [int((group == n).sum()) for n in names]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.15, 1]})
for ax in (left, right):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2)

# left side of the chart
# predicted vs actual scores
left.scatter(actual, pred, s=8, color=BLUE, alpha=0.3, linewidths=0)
left.plot([0.1, 140.7], [0.1, 140.7], color=MUTED, linestyle="--", linewidth=1.5)
left.plot(mids, medians, color=INK_2, linewidth=2)
left.text(60, 140, "perfect prediction", color=MUTED, ha="right", va="bottom")
left.text(mids[-1] * 1.15, medians[-1], "median\nprediction", color=INK_2, va="center")
left.set_xscale("log")
left.set_yscale("log")
left.set_xlim(0.08, 300)
left.set_ylim(0.08, 300)
left.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
left.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
left.grid(color=GRID, linewidth=0.8)
left.set_axisbelow(True)
left.set_xlabel("Actual hours", color=INK_2)
left.set_ylabel("Predicted hours", color=INK_2)
left.set_title("Predicted vs actual", color=INK, loc="left")

# right side of the chart
# showing error by project length
spots = np.arange(len(names))
right.bar(spots, errors, width=0.45, color=BLUE)
for spot, err in zip(spots, errors):
    right.text(spot, err + 0.02, f"{err:.2f}", ha="center", va="bottom", color=INK)
right.set_xticks(spots, [f"{n}\n{c:,} projects" for n, c in zip(names, counts)])
right.set_ylim(0, max(errors) * 1.2)
right.grid(axis="y", color=GRID, linewidth=0.8)
right.set_axisbelow(True)
right.set_ylabel("RMSLE", color=INK_2)
right.set_title("Error by project length", color=INK, loc="left")

# title and saving the plot
fig.suptitle(f"XGBoost and LightGBM, RMSLE {score:.3f} (on a 5-fold CV)", color=INK, x=0.06, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig("cv_plot.png", dpi=150, facecolor=SURFACE)

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# use a fixed rendering backend
# so the plot renders the same on any system
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from lightgbm import LGBMRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

# put root on the system path
# so that importing model.features works
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.features import prepare

# chart colors
BLUE = "#2a78d6"  # trees + Kumo, the final blend
ORANGE = "#eb6834"  # trees alone
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

DPI = 150
W_TREES = 0.20  # same blend weight as predict.py
LABELS = ["hours_spent", "log_hours", "hours_bucket"]
PLOT_PATH = ROOT / "assets" / "cv_plot.png"


# runs kumo.py on one fold in a temporary folder
def kumo_fold(train_rows, val_rows):
    # create a temporary folder
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # copy train.csv into that folder
        train_rows.to_csv(tmp / "train.csv", index=False)
        # drop the answer labels in train.csv
        val_rows.drop(columns=LABELS).to_csv(tmp / "test.csv", index=False)
        # create a model directory in the temp dir
        (tmp / "model").mkdir()
        # copy the model helpers into tmpdir/model
        for name in ["kumo.py", "kumo_patch.py", "features.py"]:
            shutil.copy(ROOT / "model" / name, tmp / "model" / name)
        # symlink the Kumo model weights into the temp dir
        (tmp / "weights").symlink_to(ROOT / "weights")
        # run kumo.py
        subprocess.run([sys.executable, str(tmp / "model" / "kumo.py")], check=True)
        # return its predictions
        return np.load(tmp / "kumo_preds.npy")


# a bar with a rounded top and a square bottom, sizes in output pixels
def bar(ax, center, height, width_px, color, radius_px=8):
    box = ax.get_window_extent()
    x_per_px = np.ptp(ax.get_xlim()) / box.width
    y_per_px = np.ptp(ax.get_ylim()) / box.height
    width, x0 = width_px * x_per_px, center - width_px * x_per_px / 2
    ax.add_patch(FancyBboxPatch((x0, 0), width, height, boxstyle=f"round,pad=0,rounding_size={radius_px * x_per_px}",
                                mutation_aspect=y_per_px / x_per_px, facecolor=color, linewidth=0))
    if height > radius_px * y_per_px:
        ax.add_patch(Rectangle((x0, 0), width, height - radius_px * y_per_px, facecolor=color, linewidth=0))


# load train.csv and prepare it
df = pd.read_csv(ROOT / "train.csv", dtype={"project_id": str})
X, Y = prepare(df)
bands = pd.qcut(Y, 10, labels=False)

# out-of-fold predictions of the trees and of Kumo, 5 folds
trees = np.zeros(len(X))
kumo = np.zeros(len(X))
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, bands)
for fold, (train_idx, val_idx) in enumerate(folds, start=1):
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
    trees[val_idx] = np.mean(preds, axis=0)
    # Kumo runs in its own process, like in predict.py
    kumo[val_idx] = kumo_fold(df.iloc[train_idx], df.iloc[val_idx])
    print(f"fold {fold} of 5 done", flush=True)

# get the predictions and score
actual = np.expm1(Y).values
pred_trees = np.clip(np.expm1(trees), 0.1, 140.7)
pred = np.clip(np.expm1(W_TREES * trees + (1 - W_TREES) * kumo), 0.1, 140.7)
score = root_mean_squared_log_error(actual, pred)
score_trees = root_mean_squared_log_error(actual, pred_trees)

# median prediction for each band of actual hours
edges = np.geomspace(0.1, 140.7, 13)
mids, medians = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    inside = (actual >= lo) & (actual < hi)
    if inside.sum() >= 20:
        mids.append(np.sqrt(lo * hi))
        medians.append(np.median(pred[inside]))

# error per project length, for the trees alone and for the final blend
names = ["< 10 h", "10–30 h", "30–100 h", "100+ h"]
group = pd.cut(actual, [0, 10, 30, 100, np.inf], right=False, labels=names)
errors = [root_mean_squared_log_error(actual[group == n], pred[group == n]) for n in names]
errors_trees = [root_mean_squared_log_error(actual[group == n], pred_trees[group == n]) for n in names]
counts = [int((group == n).sum()) for n in names]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=DPI, facecolor=SURFACE,
                                  gridspec_kw={"width_ratios": [1.15, 1]})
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
# showing error by project length, trees alone next to the blend w/ Kumo
spots = np.arange(len(names))
right.set_xticks(spots, [f"{n}\n({c:,})" for n, c in zip(names, counts)])
right.set_xlabel("Actual hours (number of projects)", color=INK_2)
right.set_xlim(-0.6, len(names) - 0.4)
right.set_ylim(0, max(errors_trees + errors) * 1.2)
right.grid(axis="y", color=GRID, linewidth=0.8)
right.set_axisbelow(True)
right.set_ylabel("RMSLE (lower is better)", color=INK_2)
right.set_title("Error by project length", color=INK, loc="left")
right.legend(handles=[Patch(color=ORANGE, label=f"Trees alone ({score_trees:.3f})"),
                      Patch(color=BLUE, label=f"Trees + Kumo (blend) ({score:.3f})")],
             loc="upper left", frameon=False, labelcolor=INK_2)

# bars are drawn after the layout is final, so their pixel sizes are right
fig.suptitle(f"0.20 trees + 0.80 Kumo Large, RMSLE {score:.3f} (on a 5-fold CV)", color=INK, x=0.06, ha="left",
             fontsize=13)
fig.tight_layout()
BAR_PX, GAP_PX = 40, 4
x_per_px = np.ptp(right.get_xlim()) / right.get_window_extent().width
shift = (BAR_PX + GAP_PX) / 2 * x_per_px
for spot, err_trees, err in zip(spots, errors_trees, errors):
    bar(right, spot - shift, err_trees, BAR_PX, ORANGE)
    bar(right, spot + shift, err, BAR_PX, BLUE)
    right.text(spot + shift, err + 0.02, f"{err:.2f}", ha="center", va="bottom", color=INK)

# save the plot
fig.savefig(PLOT_PATH, dpi=DPI, facecolor=SURFACE)
# verify that its saved
if PLOT_PATH.exists():
    print("Successfully saved the plot to: " + PLOT_PATH.as_posix())
else:
    raise SystemExit("Plot was NOT saved to: " + PLOT_PATH.as_posix())

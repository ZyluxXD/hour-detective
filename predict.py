# start the timer immediately
import time

t0 = time.monotonic()

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from model.features import prepare, row_key

TIME_LIMIT = 600  # 600 seconds, 10 minutes
SPARE = 60  # 60 seconds, spare time
W_TREES = 0.20

# get the current path
HERE = Path(__file__).parent
KUMO_PY = HERE / "model" / "kumo.py"
KUMO_OUT = HERE / "kumo_preds.npy"
PRED = HERE / "predictions.csv"
PRED_TMP = HERE / "predictions.tmp.csv"


# save helper
def save(log_preds, ids, has_hit, hit_means):
    final_log = np.where(has_hit, hit_means, log_preds)
    preds = np.clip(np.expm1(final_log), 0.1, 140.7)
    df = pd.DataFrame({"project_id": ids, "hours_spent": preds})
    df.to_csv(PRED_TMP, index=False)
    os.replace(PRED_TMP, PRED)


# run Kumo
# returns (preds, None) if it worked, or (None, reason) if not
def run_kumo(left, n_rows):
    # delete any old kumo_preds.npy
    KUMO_OUT.unlink(missing_ok=True)
    if left <= 0:
        return None, "no time left"
    try:
        # run Kumo in a new subprocess
        # torch and LightGBM in one process can hang, and a separate
        # process can be killed on timeout or for memory without
        # losing the trees-only file
        result = subprocess.run([sys.executable, str(KUMO_PY)], timeout=left)
    except subprocess.TimeoutExpired:
        # timeout expired
        return None, f"timeout after {left:.0f} s"
    if result.returncode != 0:
        # non-zero returncode
        return None, f"exit code {result.returncode}"
    if not KUMO_OUT.exists():
        # if the predictions file does not exist
        return None, "kumo_preds.npy does not exist"
    preds = np.load(KUMO_OUT)
    if preds.shape != (n_rows,):
        # if the Kumo predictions shape is incorrect
        return None, f"wrong shape {preds.shape}"
    if not np.isfinite(preds).all():
        # if the Kumo predictions return non-finite values
        return None, "non-finite values"
    return preds, None


# obtain the train and test data sets
train = pd.read_csv(HERE / "train.csv", dtype={"project_id": str})
test = pd.read_csv(HERE / "test.csv", dtype={"project_id": str})
key_cols = [c for c in test.columns if c not in ("project_id", "load_time_ms")]

# prepare X and Y
X, Y = prepare(train)

# prepare X test
X_test, _ = prepare(test)
X_test = X_test[X.columns]

# compute row keys
train_key = row_key(X, key_cols)
test_key = row_key(X_test, key_cols)
train_means = pd.Series(Y.values).groupby(train_key.values).mean()
hit_means = test_key.map(train_means).to_numpy(dtype=float)
has_hit = np.isfinite(hit_means)

for col in X.select_dtypes("category").columns:
    X_test[col] = pd.Categorical(X_test[col], categories=X[col].cat.categories)

xgb_preds = []
lgb_preds = []

# predict for 3 seeds
for seed in [0, 1, 2]:
    # fit and predict for XGBoost
    xgb = XGBRegressor(
        n_estimators=540, learning_rate=0.02, max_depth=6,
        min_child_weight=5, reg_lambda=5,
        colsample_bytree=0.5, subsample=0.8,
        tree_method="hist", enable_categorical=True,
        n_jobs=2, random_state=seed,
    )
    xgb.fit(X, Y)
    xgb_preds.append(xgb.predict(X_test))

    # fit and predict for LGBM
    lgb = LGBMRegressor(n_estimators=450, learning_rate=0.02, num_leaves=31, min_child_samples=50, reg_lambda=10,
                        colsample_bytree=0.5, subsample=0.8, subsample_freq=1, n_jobs=2, random_state=seed, verbose=-1)
    lgb.fit(X, Y)
    lgb_preds.append(lgb.predict(X_test))

# blend the two trees
trees = (np.mean(xgb_preds, axis=0) + np.mean(lgb_preds, axis=0)) / 2

# save to predictions.csv
save(trees, test["project_id"], has_hit, hit_means)

# Run Kumo
# calculate the timeout for Kumo
left = TIME_LIMIT - SPARE - (time.monotonic() - t0)
print(f"Time left: {left:.2f} sec", flush=True)
k0 = time.monotonic()
# run Kumo
kumo, reason = run_kumo(left, len(test))
kumo_secs = time.monotonic() - k0

# final results
if kumo is not None:
    final_preds = W_TREES * trees + (1 - W_TREES) * kumo
    save(final_preds, test["project_id"], has_hit, hit_means)
    print("Kumo run succeeded, ran both trees and Kumo")
else:
    print(f"Kumo will not be used in this run: {reason}")
print(f"Kumo seconds: {kumo_secs:.1f}, total seconds: {time.monotonic() - t0:.1f}, rows: {len(test)}, "
      f"duplicate hits: {int(has_hit.sum())}")

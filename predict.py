# start the timer immediately
import time

t0 = time.monotonic()

import os
import subprocess
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from model.features import prepare, row_key
from model.config import (TRAIN_CSV, TEST_CSV, TIME_LIMIT, SPARE, W_TREES, KUMO_PY, KUMO_PREDS, PREDS, PREDS_TMP,
                          SEEDS, ID_COL, TARGET, DUP_IGNORE, CLIP_LO, CLIP_HI, XGB_CONFIG, LGBM_CONFIG)


# save helper
def save(log_preds, ids, has_hit, hit_means):
    final_log = np.where(has_hit, hit_means, log_preds)
    preds = np.clip(np.expm1(final_log), CLIP_LO, CLIP_HI)
    df = pd.DataFrame({ID_COL: ids, TARGET: preds})
    df.to_csv(PREDS_TMP, index=False)
    os.replace(PREDS_TMP, PREDS)


# run Kumo
# returns (preds, None) if it worked, or (None, reason) if not
def run_kumo(left, n_rows):
    # delete any old kumo_preds.npy
    KUMO_PREDS.unlink(missing_ok=True)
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
    if not KUMO_PREDS.exists():
        # if the predictions file does not exist
        return None, "kumo_preds.npy does not exist"
    preds = np.load(KUMO_PREDS)
    if preds.shape != (n_rows,):
        # if the Kumo predictions shape is incorrect
        return None, f"wrong shape {preds.shape}"
    if not np.isfinite(preds).all():
        # if the Kumo predictions return non-finite values
        return None, "non-finite values"
    return preds, None


# obtain the train and test data sets
train = pd.read_csv(TRAIN_CSV, dtype={ID_COL: str})
test = pd.read_csv(TEST_CSV, dtype={ID_COL: str})
key_cols = [c for c in test.columns if c not in DUP_IGNORE]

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

# predict for each seed
for seed in SEEDS:
    # fit and predict for XGBoost
    xgb = XGBRegressor(**XGB_CONFIG, random_state=seed)
    xgb.fit(X, Y)
    xgb_preds.append(xgb.predict(X_test))

    # fit and predict for LGBM
    lgb = LGBMRegressor(**LGBM_CONFIG, random_state=seed)
    lgb.fit(X, Y)
    lgb_preds.append(lgb.predict(X_test))

# blend the two trees
trees = (np.mean(xgb_preds, axis=0) + np.mean(lgb_preds, axis=0)) / 2

# save to predictions.csv
save(trees, test[ID_COL], has_hit, hit_means)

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
    save(final_preds, test[ID_COL], has_hit, hit_means)
    print("Kumo run succeeded, ran both trees and Kumo")
else:
    print(f"Kumo will not be used in this run: {reason}")
print(f"Kumo seconds: {kumo_secs:.1f}, total seconds: {time.monotonic() - t0:.1f}, rows: {len(test)}, "
      f"duplicate hits: {int(has_hit.sum())}")

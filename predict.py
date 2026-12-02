# reads train.csv and test.csv from this folder and writes predictions.csv next to this file
# (the full paths are in model/config.py)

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

from model.features import prepare, row_key, repo_twins
from model.config import (TRAIN_CSV, TEST_CSV, PREDS, PREDS_TMP, ID_COL, TARGET, DUP_IGNORE, SEEDS,
                          XGB_CONFIG, LGBM_CONFIG, CLIP_LO, CLIP_HI, W_KUMO, W_CAUSILO, W_ALL,
                          TIME_LIMIT, SPARE, KUMO_RESERVE, KUMO_PY, KUMO_PREDS, CAUSILO_PY, CAUSILO_PREDS,
                          GIT_COLS, CODE_COLS, TWIN_PUSH_STRENGTH, TWIN_MAX_PUSH, TWIN_MIN_GROUP,
                          TWIN_MAX_GROUP)


# save helper
def save(log_preds, ids, has_hit, hit_means):
    final_log = np.where(has_hit, hit_means, log_preds)
    preds = np.clip(np.expm1(final_log), CLIP_LO, CLIP_HI)
    df = pd.DataFrame({ID_COL: ids, TARGET: preds})
    df.to_csv(PREDS_TMP, index=False)
    os.replace(PREDS_TMP, PREDS)


# run one of the tabular foundation models
# returns (preds, None) if it worked, or (None, reason) if not
def run_child(script, out_path, left, n_rows):
    # delete any old out paths
    out_path.unlink(missing_ok=True)
    if left <= 0:
        return None, "no time left"
    try:
        # run in a new subprocess
        # torch and LightGBM in one process can hang, and a separate
        # process can be killed on timeout or for memory without
        # losing the trees-only file
        result = subprocess.run([sys.executable, str(script)], timeout=left)
    except subprocess.TimeoutExpired:
        # timeout expired
        return None, f"timeout after {left:.0f} s"
    if result.returncode != 0:
        # non-zero returncode
        return None, f"exit code {result.returncode}"
    if not out_path.exists():
        # if the predictions file does not exist
        return None, f"{out_path.name} does not exist"
    preds = np.load(out_path)
    if preds.shape != (n_rows,):
        # if the predictions shape is incorrect
        return None, f"wrong shape {preds.shape}"
    if not np.isfinite(preds).all():
        # if the predictions return non-finite values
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

# repo twins detection
# test rows that share a repo with training rows but aren't exact duplicates
# Kumo and Causilo copy those twins' hours too much, so the full blend becomes pushed a bit away
twin_mean, twin_size = repo_twins(X, X_test, Y, GIT_COLS + CODE_COLS)
use_twin = ~has_hit & (twin_size >= TWIN_MIN_GROUP) & (twin_size <= TWIN_MAX_GROUP) & np.isfinite(twin_mean)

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

# the blend that is in predictions.csv right now
blend = "trees only"

# Run Causilo
# calculate the timeout, keeping KUMO_RESERVE seconds for Kumo
left = TIME_LIMIT - SPARE - (time.monotonic() - t0)
causilo_left = left - KUMO_RESERVE
print(f"Time left: {left:.2f} sec, Causilo gets {causilo_left:.2f} sec", flush=True)
c0 = time.monotonic()
# run the child process
causilo, reason = run_child(CAUSILO_PY, CAUSILO_PREDS, causilo_left, len(test))
causilo_secs = time.monotonic() - c0

if causilo is not None:
    preds = W_CAUSILO[0] * trees + W_CAUSILO[1] * causilo
    save(preds, test[ID_COL], has_hit, hit_means)
    blend = f"{W_CAUSILO[0]:.2f} trees + {W_CAUSILO[1]:.2f} Causilo"
    print("Causilo run succeeded")
else:
    print(f"Causilo run failed: {reason}")

# Run Kumo
# calculate the timeout
left = TIME_LIMIT - SPARE - (time.monotonic() - t0)
print(f"Time left: {left:.2f} sec", flush=True)
k0 = time.monotonic()
# run the child process
kumo, reason = run_child(KUMO_PY, KUMO_PREDS, left, len(test))
kumo_secs = time.monotonic() - k0

# final results
if kumo is not None:
    print("Kumo run succeeded")
    if causilo is not None:
        preds = W_ALL[0] * trees + W_ALL[1] * kumo + W_ALL[2] * causilo
        # twin decopy
        delta = np.clip(-TWIN_PUSH_STRENGTH * (twin_mean - preds), -TWIN_MAX_PUSH, TWIN_MAX_PUSH)
        preds = np.where(use_twin, preds + delta, preds)
        save(preds, test[ID_COL], has_hit, hit_means)
        blend = f"{W_ALL[0]:.2f} trees + {W_ALL[1]:.2f} Kumo + {W_ALL[2]:.2f} Causilo"
    else:
        preds = W_KUMO[0] * trees + W_KUMO[1] * kumo
        save(preds, test[ID_COL], has_hit, hit_means)
        blend = f"{W_KUMO[0]:.2f} trees + {W_KUMO[1]:.2f} Kumo"
else:
    print(f"Kumo run failed: {reason}")
print(f"Blend used: {blend}")
print(
    f"Causilo seconds: {causilo_secs:.1f}, Kumo seconds: {kumo_secs:.1f}, "
    f"total seconds: {time.monotonic() - t0:.1f}, rows: {len(test)}, "
    f"duplicate hits: {int(has_hit.sum())}, twin rows: {int(use_twin.sum())}")

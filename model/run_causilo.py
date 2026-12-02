# start the time counting before anything else
import time

t0 = time.perf_counter()

# set the HF Hub env var before importing anything else
# so that the causilo package
# does not try to connect to HF
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import json
import pandas as pd
import numpy as np
import torch
from features import prepare, row_key
from config import ID_COL, N_THREADS, CAUSILO_HOST_MB, TRAIN_CSV, TEST_CSV, CAUSILO_WEIGHTS, SHARD_PATTERN, CODE_COLS, \
    GIT_COLS, CAUSILO_ESTIMATORS, CAUSILO_SEED, CAUSILO_PREDS_TMP, CAUSILO_PREDS
import causilo
from causilo import CausiloRegressor
from causilo.v1_5.nn.checkpoint import validate_checkpoint, build_model
from causilo.v1_5.execution.precision import place_model, supports_bf16
from causilo.v1_5.engine import resolve_device

torch.set_num_threads(N_THREADS)
import causilo.v1_5.execution.memory as cmem
import causilo.v1_5.execution.direct as cdir


# memory overrides so it fits in the runner's 4gb
# on Linux, causilo counts the memory-mapped weights as used memory
# so it thinks almost no RAM is free and splits the work into tiny batches, which is very slow
# so we tell it a fixed amount is free instead
def override(*args, **kwargs):
    return CAUSILO_HOST_MB * 2 ** 20


cmem.host_available_bytes = override
# run the ensemble members one at a time
cdir._ENSEMBLE_BATCH_SIZE = 1

# obtain the train and test data sets
train = pd.read_csv(TRAIN_CSV, dtype={ID_COL: str})
test = pd.read_csv(TEST_CSV, dtype={ID_COL: str})
n = len(train)

stacked = pd.concat([train, test], ignore_index=True)
X, Y = prepare(stacked, features=False)
assert X.shape[1] == 69, f"Expected 69 base columns, got {X.shape[1]}"

git_key = row_key(X, GIT_COLS)
X["git_group_n"] = git_key.map(git_key.value_counts()).astype(np.float64)

code_key = row_key(X, CODE_COLS)
code_counts = code_key.map(code_key.value_counts()).astype(np.float64)
no_code_mask = X["lines_of_code"].isna() | (X["lines_of_code"] == 0)
X["code_group_n"] = code_counts.where(~no_code_mask, 1.0).astype(np.float64)

# verify shape and the two column names
assert X.shape[1] == 71, f"Expected 71 columns, got {X.shape[1]}"
assert list(X.columns[-2:]) == ["git_group_n", "code_group_n"]

assert np.isfinite(Y.iloc[:n]).all(), "Train targets must be finite"
assert np.isnan(Y.iloc[n:]).all(), "Test targets must be NaN"

# verify every column is numeric or category
bad_cols = [
    col
    for col, dtype in X.dtypes.items()
    if not (
            pd.api.types.is_numeric_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
    )
]
assert not bad_cols, f"Invalid column dtypes for Causilo: {bad_cols}"

context = X.iloc[:n]
y = Y.iloc[:n].to_numpy(dtype=np.float64)
query = X.iloc[n:]

shard_paths = sorted(CAUSILO_WEIGHTS.glob(SHARD_PATTERN))
assert shard_paths, f"No weight shards found in {CAUSILO_WEIGHTS}"

# merge the shards
# weights_only=True means torch.load can only read tensors, so the files can't run any code
merged = {}
for path in shard_paths:
    shard = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    # no weight should be in two shards
    assert not (merged.keys() & shard.keys()), f"Duplicate weights in {path.name}"
    merged.update(shard)

# the shards are stored as float16 to fit the repo under 1 GB
# so turn them back into float32, which the model runs in
merged = {key: tensor.float() for key, tensor in merged.items()}

# read the model config that sits next to the shards
cfg = json.loads((CAUSILO_WEIGHTS / "config.json").read_text())
assert cfg["task"] == "regression", f"Expected regression weights, got {cfg['task']}"

# records every time the loader below runs
hook_calls = []


# builds the model from our shards instead of downloading it from HF
# it returns the same thing as causilo's own load_pretrained_model
def load_from_shards(task, model_version="1.5", device="cpu"):
    assert task == "regression", f"Expected a regression model, got {task}"
    assert model_version == "1.5", f"Expected Causilo 1.5, got {model_version}"
    hook_calls.append(task)
    target = resolve_device(device)
    model = build_model(validate_checkpoint(cfg), merged)
    return place_model(model, target, bf16_output_projection=supports_bf16(target))


# causilo looks this function up when it fits, so replacing it makes it use our shards
causilo.load_pretrained_model = load_from_shards

reg = CausiloRegressor(n_estimators=CAUSILO_ESTIMATORS, random_state=CAUSILO_SEED, device="cpu", use_kv_cache=False)
reg.fit(context, y)

# make sure the weights came from our shards
assert hook_calls, "Causilo did not load its weights from the shards"

preds = np.asarray(reg.predict(query), dtype=np.float64).reshape(-1)

# verify one finite prediction per test row
assert preds.shape == (len(test),), f"Expected {len(test)} predictions, got {preds.shape}"
assert np.isfinite(preds).all(), "Causilo predictions must be finite"

np.save(CAUSILO_PREDS_TMP, preds)
os.replace(CAUSILO_PREDS_TMP, CAUSILO_PREDS)

elapsed = time.perf_counter() - t0
print(
    f"rows={len(preds)} time={elapsed:.2f}s "
    f"min={preds.min():.6f} mean={preds.mean():.6f} max={preds.max():.6f}"
)

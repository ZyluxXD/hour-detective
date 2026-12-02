# start the time counting before anything else
import time

t0 = time.perf_counter()

# set the HF Hub env var before importing anything else
# so that sdm, which imports huggingface_hub
# does not fail because of a lack of internet
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import pandas as pd
import numpy as np
import torch
import sdm
from sdm.task import Task
from features import prepare, row_key
from config import ID_COL, N_THREADS, KUMO_CHUNK_MB, TRAIN_CSV, TEST_CSV, GIT_COLS, CODE_COLS, WEIGHTS, SHARD_PATTERN, \
    KUMO_ESTIMATORS, KUMO_PREDS_TMP, KUMO_PREDS, KUMO_SEED, KUMO_SIZE
import kumo_patch

torch.set_num_threads(N_THREADS)
kumo_patch.apply(KUMO_CHUNK_MB)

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

X["target"] = Y

# verify shape and the three column names
assert X.shape[1] == 72, f"Expected 72 columns, got {X.shape[1]}"
assert list(X.columns[-3:]) == ["git_group_n", "code_group_n", "target"]

target_vals = X["target"].to_numpy()
assert np.isfinite(target_vals[:n]).all(), "Train targets must be finite"
assert np.isnan(target_vals[n:]).all(), "Test targets must be NaN"

# verify every column is numeric or category
bad_cols = [
    col
    for col, dtype in X.dtypes.items()
    if not (
            pd.api.types.is_numeric_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
    )
]
assert not bad_cols, f"Invalid column dtypes for infer_stypes: {bad_cols}"

model = sdm.models.KumoTabular(task="regression", size=KUMO_SIZE, pretrained=False, device="meta")

shard_paths = list(WEIGHTS.glob(SHARD_PATTERN))
assert shard_paths, f"No weight shards found in {WEIGHTS}"

merged = {}
for path in shard_paths:
    merged.update(
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    )

# the shards are stored as float16 to fit the repo under 1 GB
# so turn them back into float32, which the model runs in
merged = {key: tensor.float() for key, tensor in merged.items()}

reg_model = model.models[Task.regression]
reg_model.load_state_dict(merged, strict=True, assign=True)
reg_model.eval()
del merged

stypes = sdm.infer_stypes(X, overrides={"target": "numerical"})
T = sdm.TableTensor.from_pandas(df=X, stypes=stypes, device="cpu")

ctx_x = T[:n].drop_columns("target")
ctx_y = T[:n, "target"]
query = T[n:].drop_columns("target")

with torch.inference_mode():
    out = model(
        ctx_x,
        ctx_y,
        query,
        num_estimators=KUMO_ESTIMATORS,
        generator=torch.Generator().manual_seed(KUMO_SEED),
    )

preds = out.numerical.to(torch.float64).mean(dim=-1).cpu().numpy().reshape(-1)

np.save(KUMO_PREDS_TMP, preds)
os.replace(KUMO_PREDS_TMP, KUMO_PREDS)

elapsed = time.perf_counter() - t0
print(
    f"rows={len(preds)} time={elapsed:.2f}s "
    f"min={preds.min():.6f} mean={preds.mean():.6f} max={preds.max():.6f}"
)

# start the time counting before anything else
import time

t0 = time.perf_counter()

# set the HF Hub env var before importing anything else
# so that sdm, which imports huggingface_hub
# does not fail because of a lack of internet
import os

os.environ["HF_HUB_OFFLINE"] = "1"

from pathlib import Path
import pandas as pd
import numpy as np
import torch
import sdm
from sdm.task import Task
from features import prepare, row_key
import kumo_patch

torch.set_num_threads(2)
kumo_patch.apply(64)

# get the current path
HERE = Path(__file__).parent
ROOT = HERE.parent
# obtain the train and test data sets
train = pd.read_csv(ROOT / "train.csv", dtype={"project_id": str})
test = pd.read_csv(ROOT / "test.csv", dtype={"project_id": str})
n = len(train)

stacked = pd.concat([train, test], ignore_index=True)
X, Y = prepare(stacked, features=False)
assert X.shape[1] == 69, f"Expected 69 base columns, got {X.shape[1]}"

GIT_COLS = [
    "num_commits",
    "active_commit_days",
    "project_span_days",
    "lines_added_total",
    "lines_deleted_total",
    "max_lines_in_one_commit",
    "avg_commit_msg_length",
    "median_lines_per_commit",
]

CODE_COLS = [
    "lines_of_code",
    "num_source_files",
    "num_directories",
    "num_image_files",
    "avg_file_length",
    "comment_line_ratio",
    "asset_size_mb",
]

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

model = sdm.models.KumoTabular(task="regression", size="large", pretrained=False, device="meta")

shard_paths = list(Path(ROOT / "weights/large").glob("shard_*.pt"))
assert shard_paths, "No weight shards found in weights/large/"

merged = {}
for path in shard_paths:
    merged.update(
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    )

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
        num_estimators=2,
        generator=torch.Generator().manual_seed(0),
    )

preds = out.numerical.to(torch.float64).mean(dim=-1).cpu().numpy().reshape(-1)

tmp_path = ROOT / "kumo_preds.tmp.npy"
out_path = ROOT / "kumo_preds.npy"
np.save(tmp_path, preds)
os.replace(tmp_path, out_path)

elapsed = time.perf_counter() - t0
print(
    f"rows={len(preds)} time={elapsed:.2f}s "
    f"min={preds.min():.6f} mean={preds.mean():.6f} max={preds.max():.6f}"
)

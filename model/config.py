# constants and other configs
from pathlib import Path

# ----- File paths -----

# root path
ROOT = Path(__file__).resolve().parents[1]

# the train and test CSVs
TRAIN_CSV = ROOT / "train.csv"
TEST_CSV = ROOT / "test.csv"

# weights for Kumo
WEIGHTS = ROOT / "weights" / "large"

# weights for Causilo
CAUSILO_WEIGHTS = ROOT / "weights" / "causilo"

# pattern for finding shard files for Kumo
SHARD_PATTERN = "shard_*.pt"

# location of kumo.py
KUMO_PY = ROOT / "model" / "kumo.py"

# temp path of kumo predictions
KUMO_PREDS_TMP = ROOT / "kumo_preds.tmp.npy"

# file path where kumo.py writes its predictions
KUMO_PREDS = ROOT / "kumo_preds.npy"

# location of run_causilo.py
# I would have named it "causilo.py"
# but the package itself is named "causilo"
CAUSILO_PY = ROOT / "model" / "run_causilo.py"

# temp path of causilo predictions
CAUSILO_PREDS_TMP = ROOT / "causilo_preds.tmp.npy"

# file path of final causilo predictions
CAUSILO_PREDS = ROOT / "causilo_preds.npy"

# temp path of final predictions
PREDS_TMP = ROOT / "predictions.tmp.csv"

# final predictions.csv path
PREDS = ROOT / "predictions.csv"

# chart path
PLOT_PATH = ROOT / "assets" / "cv_plot.png"

# ----- Columns -----

# column name for project ids
ID_COL = "project_id"

# the column to target
TARGET = "hours_spent"

# answer column labels
LABELS = ["hours_spent", "log_hours", "hours_bucket"]

# ignore for duplicate searching
DUP_IGNORE = [ID_COL, "load_time_ms"]

# ----- Runner limits -----

# number of threads the runner has
N_THREADS = 2

# the time limit of the runner in seconds
TIME_LIMIT = 600  # 10 minutes

# time left to spare for leftover execution after both tabular foundation models' predictions, in seconds
SPARE = 60  # 1 minute

# time kept back for Kumo while Causilo runs, in seconds
# so a stuck Causilo can't use up Kumo's time
KUMO_RESERVE = 250

# ----- Model settings -----

# clipping limits
CLIP_LO = 0.1
CLIP_HI = 140.7

# weights for the trees and Kumo only blend
W_KUMO = (0.20, 0.80)  # trees, Kumo

# weights for the trees, Kumo, and Causilo blend
W_ALL = (0.10, 0.40, 0.50)  # trees, Kumo, Causilo

# weights for the trees and Causilo only blend
W_CAUSILO = (0.15, 0.85)  # trees, Causilo

# how far to push the model's prediction away from
# its repo twins' mean, if a repo twin is found
TWIN_PUSH_STRENGTH = 0.35

# cap the twin adjustment by this amount
# in log space
TWIN_MAX_PUSH = 0.15

# smallest repo group for twin detection
TWIN_MIN_GROUP = 2

# biggest repo group for twin detection
TWIN_MAX_GROUP = 6

# seeds to use in the predictions
SEEDS = (0, 1, 2)

# settings for XGBoost
XGB_CONFIG = {"n_estimators": 540, "learning_rate": 0.02, "max_depth": 6,
              "min_child_weight": 5, "reg_lambda": 5,
              "colsample_bytree": 0.5, "subsample": 0.8,
              "tree_method": "hist", "enable_categorical": True,
              "n_jobs": N_THREADS}

# settings for LightGBM
LGBM_CONFIG = {
    "n_estimators": 450, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 50, "reg_lambda": 10,
    "colsample_bytree": 0.5, "subsample": 0.8, "subsample_freq": 1, "n_jobs": N_THREADS, "verbose": -1}

# ----- Kumo settings -----

# the size of the kumo model
KUMO_SIZE = "large"

# number of estimators in Kumo
KUMO_ESTIMATORS = 2

# the seed to use with Kumo (one pass)
KUMO_SEED = 0

# the Kumo patch's chunk budget, in MB
KUMO_CHUNK_MB = 64

# git-related and code-related columns for Kumo-only features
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

# ----- Causilo settings -----

# number of estimators to use in causilo
CAUSILO_ESTIMATORS = 1

# seed to use for causilo predictions
CAUSILO_SEED = 0

# amount of free ram causilo is told it has, in MB
# it sizes its batches from this (it's not a hard cap)
CAUSILO_HOST_MB = 500

# ----- Validation settings -----

# number of folds to run in validation
N_FOLDS = 5

# number of bands to split in validation
N_BANDS = 10

# the seeds to run validation on
CV_SEEDS = (0, 1, 2)

# maximum amount of trees for the tree models (XGBoost & LightGBM)
# it is set to a high number so early-stopping can run
VALIDATE_MAX_TREES = 3000

# amount of rounds for early stopping
EARLY_STOP_ROUNDS = 100

import numpy as np
import pandas as pd

ORDER = {
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}


def add_features(X):
    # create copy of X
    X = X.copy()
    # adding features to X

    # exact lines of code feature
    X["loc_exact"] = (X["avg_file_length"] * X["num_source_files"]).fillna(0)

    # pace of work features
    X["lines_per_active_day"] = X["lines_added_total"] / X["active_commit_days"]
    X["commits_per_active_day"] = X["num_commits"] / X["active_commit_days"]
    X["active_share_of_span"] = X["active_commit_days"] / (X["project_span_days"] + 1)

    # how the code arrived into the project (dumped at once or built up over time)
    X["history_coverage"] = X["lines_added_total"] / (X["loc_exact"] + 1)
    X["net_lines"] = X["lines_added_total"] - X["lines_deleted_total"]
    X["first_commit_code"] = X["pct_code_in_first_commit"] * X["loc_exact"]
    X["incremental_code"] = (1 - X["pct_code_in_first_commit"]) * X["loc_exact"]
    X["max_commit_share"] = X["max_lines_in_one_commit"] / (X["lines_added_total"] + 1)

    # art effort
    X["assets_total"] = X[["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"]].sum(axis=1)
    # how much is missing
    X["n_missing"] = X.isna().sum(axis=1)
    # commit messages
    X["generic_commits"] = X["pct_generic_commit_msgs"] * X["num_commits"]
    X["meaningful_commits"] = (1 - X["pct_generic_commit_msgs"]) * X["num_commits"]
    X["loc_per_file"] = X["loc_exact"] / (X["num_source_files"] + 1)
    return X


# prepare data
def prepare(df, features: bool = True):
    # drop label columns if they exist
    X = df.drop(columns=["hours_spent", "log_hours", "hours_bucket", "project_id"], errors="ignore")
    for col, mapping in ORDER.items():
        X[col] = X[col].astype("string").map(mapping).astype(float)
    # only train has labels
    Y = np.log1p(df["hours_spent"]) if "hours_spent" in df.columns else None
    # add features
    if features:
        X = add_features(X)
    # account for infinities
    X = X.replace([np.inf, -np.inf], np.nan)
    # prepare for the models
    for col in X.select_dtypes(exclude=["number", "bool"]).columns:
        vals = set(X[col].dropna().unique())
        if vals <= {True, False}:
            X[col] = X[col].astype(float)
        else:
            X[col] = X[col].astype("category")
    for col in X.select_dtypes("bool").columns:
        X[col] = X[col].astype(float)
    return X, Y


# duplicate detection helper
def row_key(X: pd.DataFrame, cols: list[str]) -> pd.Series:
    if not cols:
        return pd.Series("", index=X.index, dtype=str)

    parts = []
    for c in cols:
        v = X[c]
        if isinstance(v.dtype, pd.CategoricalDtype):
            obj = v.astype(object)
            part = obj.where(v.notna(), "NA").astype(str)
        else:
            sub = v.astype(np.float64).round(6)
            part = sub.where(sub.notna(), "NA").astype(str)
        parts.append(part)
    return pd.concat(parts, axis=1).agg("|".join, axis=1)


def repo_twins(X, X_test, Y, cols):
    # mask rows without any code lines
    train_with_code = X["lines_of_code"].notna() & (X["lines_of_code"] != 0)
    test_with_code = X_test["lines_of_code"].notna() & (X_test["lines_of_code"] != 0)

    # get the row keys for the two
    train_keys = row_key(X, cols)
    test_keys = row_key(X_test, cols)

    # count each key accross train and test
    all_code_keys = pd.concat([train_keys[train_with_code], test_keys[test_with_code]], ignore_index=True)
    group_count = all_code_keys.value_counts()

    # get the twin mean of Y over code
    y_series = pd.Series(Y, index=X.index)
    twin_means = y_series[train_with_code].groupby(train_keys[train_with_code]).mean()

    # map the test keys and ensure the masking of codeless projects
    test_twin_mean = test_keys.map(twin_means).where(test_with_code, np.nan).to_numpy(dtype=np.float64)
    test_group_size = test_keys.map(group_count).fillna(0).where(test_with_code, np.nan).to_numpy(dtype=np.float64)

    return test_twin_mean, test_group_size

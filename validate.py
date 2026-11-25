import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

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
def prepare(df):
    # drop label columns if they exist
    X = df.drop(columns=["hours_spent", "log_hours", "hours_bucket", "project_id"], errors="ignore")
    for col, mapping in ORDER.items():
        X[col] = X[col].astype("string").map(mapping).astype(float)
    # only train has labels
    Y = np.log1p(df["hours_spent"]) if "hours_spent" in df.columns else None
    # add features
    X = add_features(X)
    # account for infinities
    X = X.replace([np.inf, -np.inf], np.nan)
    # prepare for tree models
    for col in X.select_dtypes(exclude=["number", "bool"]).columns:
        vals = set(X[col].dropna().unique())
        if vals <= {True, False}:
            X[col] = X[col].astype(float)
        else:
            X[col] = X[col].astype("category")
    for col in X.select_dtypes("bool").columns:
        X[col] = X[col].astype(float)
    return X, Y


def cv_score(make_model, X, Y):
    # cut Y into 10 bands
    bands = pd.qcut(Y, 10, labels=False)
    scores = []
    all_preds = []
    best_iters = []
    # 3 round stratified CV
    for seed in [0, 1, 2]:
        # create the stratified kfold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(X))
        # fit the model and predict
        for train_idx, val_idx in skf.split(X, bands):
            x_tr, y_tr = X.iloc[train_idx], Y.iloc[train_idx]
            x_val, y_val = X.iloc[val_idx], Y.iloc[val_idx]

            model = make_model()

            # fitting, early stopping, and predicting
            # separated for XGBoost and LightGBM
            if isinstance(model, XGBRegressor):
                model.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], verbose=False)
                best_iters.append(model.best_iteration)
            elif isinstance(model, LGBMRegressor):
                model.fit(x_tr, y_tr, eval_X=x_val, eval_y=y_val, eval_metric="rmse",
                          callbacks=[early_stopping(stopping_rounds=100, verbose=False)])
                best_iters.append(model.best_iteration_)
            oof[val_idx] = model.predict(x_val)
        # clip and convert the predictions,
        # then append the score
        preds = np.clip(np.expm1(oof), 0, 140.7)
        scores.append(root_mean_squared_log_error(np.expm1(Y), preds))
        all_preds.append(preds)

    print("Tree count:", end=" ")
    print(np.mean(best_iters))
    print("CV Scores:", end=" ")
    print(scores)
    # scores for the three rounds
    # return the average of the scores and predictions
    return np.mean(scores), np.mean(all_preds, axis=0)


if __name__ == "__main__":
    # read data
    df = pd.read_csv("train.csv")
    # prepare data
    X, Y = prepare(df)
    # compute random guess baseline
    guess = np.expm1(Y.mean())
    print("Baseline:", end=" ")
    print(root_mean_squared_log_error(np.expm1(Y), np.full(len(Y), guess)))


    # builder for XGBoost
    def build_xgb():
        return XGBRegressor(
            n_estimators=3000, early_stopping_rounds=100, learning_rate=0.02, max_depth=6,
            min_child_weight=5, reg_lambda=5,
            colsample_bytree=0.5, subsample=0.8,
            tree_method="hist", enable_categorical=True,
            n_jobs=2, random_state=0,
        )


    # builder for LightGBM
    def build_lgb():
        return LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=31, min_child_samples=50, reg_lambda=10,
                             colsample_bytree=0.5,
                             subsample=0.8, subsample_freq=1, n_jobs=2, random_state=0, verbose=-1)


    # predict for XGBoost
    print("XGB:")
    score_xgb, preds_xgb = cv_score(build_xgb, X, Y)
    print("Mean XGBoost Score:", end=" ")
    print(score_xgb)

    # predict for LightGBM
    print("LGBM:")
    score_lgb, preds_lgb = cv_score(build_lgb, X, Y)
    print("Mean LightGBM Score:", end=" ")
    print(score_lgb)

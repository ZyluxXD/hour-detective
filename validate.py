import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor


# prepare data
def prepare(df):
    # drop label columns if they exist
    X = df.drop(columns=["hours_spent", "log_hours", "hours_bucket", "project_id"], errors="ignore")
    # only train has labels
    Y = np.log1p(df["hours_spent"]) if "hours_spent" in df.columns else None
    # account for infinities
    X = X.replace([np.inf, -np.inf], np.nan)
    # prepare for XGBoost
    for col in X.select_dtypes(exclude=["number", "bool"]).columns:
        vals = set(X[col].dropna().unique())
        if vals <= {True, False}:
            X[col] = X[col].astype(float)
        else:
            X[col] = X[col].astype("category")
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
            model.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], verbose=False)
            best_iters.append(model.best_iteration)
            oof[val_idx] = model.predict(x_val)
        # clip and convert the predictions,
        # then append the score
        preds = np.clip(np.expm1(oof), 0, 140.7)
        scores.append(root_mean_squared_log_error(np.expm1(Y), preds))
        all_preds.append(preds)

    print(np.mean(best_iters))
    print(scores)  # scores for the three rounds
    # return the average of the scores and predictions
    return np.mean(scores), np.mean(all_preds, axis=0)


if __name__ == "__main__":
    # read data
    df = pd.read_csv("train.csv")
    # prepare data
    X, Y = prepare(df)
    # compute random guess baseline
    guess = np.expm1(Y.mean())
    print(root_mean_squared_log_error(np.expm1(Y), np.full(len(Y), guess)))


    # load XGB model and predict
    def build_model():
        return XGBRegressor(
            n_estimators=3000, early_stopping_rounds=100, learning_rate=0.02, max_depth=6,
            min_child_weight=5, reg_lambda=5,
            colsample_bytree=0.5, subsample=0.8,
            tree_method="hist", enable_categorical=True,
            n_jobs=2, random_state=0,
        )


    # predict and obtain the score
    score, preds = cv_score(build_model, X, Y)
    print(score)

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

# put root on the system path
# so that importing model.features works
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from model.features import prepare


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
    df = pd.read_csv(ROOT / "train.csv")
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

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

# put root on the system path
# so that importing model.features & model.config works
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from model.features import prepare
from model.config import (CV_SEEDS, N_FOLDS, N_BANDS, CLIP_LO, CLIP_HI, TRAIN_CSV, XGB_CONFIG, LGBM_CONFIG,
                          VALIDATE_MAX_TREES, EARLY_STOP_ROUNDS)


def cv_score(make_model, X, Y):
    # cut Y into N_BANDS bands
    bands = pd.qcut(Y, N_BANDS, labels=False)
    scores = []
    all_preds = []
    best_iters = []
    # one round of stratified CV per seed
    for seed in CV_SEEDS:
        # create the stratified kfold
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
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
                          callbacks=[early_stopping(stopping_rounds=EARLY_STOP_ROUNDS, verbose=False)])
                best_iters.append(model.best_iteration_)
            oof[val_idx] = model.predict(x_val)
        # clip and convert the predictions,
        # then append the score
        preds = np.clip(np.expm1(oof), CLIP_LO, CLIP_HI)
        scores.append(root_mean_squared_log_error(np.expm1(Y), preds))
        all_preds.append(preds)

    print("Tree count:", end=" ")
    print(np.mean(best_iters))
    print("CV Scores:", end=" ")
    print(scores)
    # scores for each round
    # return the average of the scores and predictions
    return np.mean(scores), np.mean(all_preds, axis=0)


if __name__ == "__main__":
    # read data
    df = pd.read_csv(TRAIN_CSV)
    # prepare data
    X, Y = prepare(df)
    # compute random guess baseline
    guess = np.expm1(Y.mean())
    print("Baseline:", end=" ")
    print(root_mean_squared_log_error(np.expm1(Y), np.full(len(Y), guess)))


    # builder for XGBoost
    def build_xgb():
        # same settings used in predict.py, but with room for early stopping
        params = {**XGB_CONFIG, "n_estimators": VALIDATE_MAX_TREES}
        return XGBRegressor(**params, early_stopping_rounds=EARLY_STOP_ROUNDS, random_state=0)


    # builder for LightGBM
    def build_lgb():
        # same settings used in predict.py, but with room for early stopping
        params = {**LGBM_CONFIG, "n_estimators": VALIDATE_MAX_TREES}
        return LGBMRegressor(**params, random_state=0)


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

from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from features import prepare

# get the current path
HERE = Path(__file__).parent

# obtain the train and test data sets
train = pd.read_csv(HERE / "train.csv", dtype={"project_id": str})
test = pd.read_csv(HERE / "test.csv", dtype={"project_id": str})

# prepare X and Y
X, Y = prepare(train)

# prepare X test
X_test, _ = prepare(test)
X_test = X_test[X.columns]
for col in X.select_dtypes("category").columns:
    X_test[col] = pd.Categorical(X_test[col], categories=X[col].cat.categories)

xgb_preds = []
lgb_preds = []

# predict for 3 seeds
for seed in [0, 1, 2]:
    # fit and predict for XGBoost
    xgb = XGBRegressor(
        n_estimators=540, learning_rate=0.02, max_depth=6,
        min_child_weight=5, reg_lambda=5,
        colsample_bytree=0.5, subsample=0.8,
        tree_method="hist", enable_categorical=True,
        n_jobs=2, random_state=seed,
    )
    xgb.fit(X, Y)
    xgb_preds.append(xgb.predict(X_test))

    # fit and predict for LGBM
    lgb = LGBMRegressor(n_estimators=450, learning_rate=0.02, num_leaves=31, min_child_samples=50, reg_lambda=10,
                        colsample_bytree=0.5, subsample=0.8, subsample_freq=1, n_jobs=2, random_state=seed, verbose=-1)
    lgb.fit(X, Y)
    lgb_preds.append(lgb.predict(X_test))

trees = (np.mean(xgb_preds, axis=0) + np.mean(lgb_preds, axis=0)) / 2
preds = np.clip(np.expm1(trees), 0.1, 140.7)

# save to predictions.csv
pd.DataFrame({"project_id": test["project_id"], "hours_spent": preds}).to_csv(HERE / "predictions.csv", index=False)

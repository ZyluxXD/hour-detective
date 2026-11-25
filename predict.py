from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from validate import prepare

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

# create the model
model = XGBRegressor(
    n_estimators=700, learning_rate=0.02, max_depth=6,
    min_child_weight=5, reg_lambda=5,
    colsample_bytree=0.5, subsample=0.8,
    tree_method="hist", enable_categorical=True,
    n_jobs=2, random_state=0,
)

# fit the model
model.fit(X, Y)

# predict
preds = model.predict(X_test)
preds = np.clip(np.expm1(preds), 0, 140.7)

# save to predictions.csv
pd.DataFrame({"project_id": test["project_id"], "hours_spent": preds}).to_csv(HERE / "predictions.csv", index=False)

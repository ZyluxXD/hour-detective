import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# prepare data
def prepare(df):
    # split X and Y
    X = df.drop(columns=["hours_spent","log_hours","hours_bucket", "project_id"])
    Y = np.log1p(df["hours_spent"])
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

# split into train and test
def split(X, Y):
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
    return X_train, X_val, Y_train, Y_val


if __name__ == "__main__":
    # read data
    df = pd.read_csv("train.csv")
    # prepare data
    X, Y = prepare(df)
    x_train, x_val, y_train, y_val = split(X, Y)
    # compute random guess baseline
    guess = np.expm1(y_train.mean())
    print(root_mean_squared_log_error(np.expm1(y_val), np.full(len(y_val), guess)))
    # load XGB model and predict
    model = XGBRegressor(n_estimators=700, max_depth=6, learning_rate=0.03, enable_categorical=True).fit(x_train, y_train)
    preds = np.expm1(model.predict(x_val))
    preds = np.clip(preds, 0, 140.7)
    print(root_mean_squared_log_error(np.expm1(y_val), preds))


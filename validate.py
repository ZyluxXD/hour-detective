import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_log_error

if __name__ == '__main__':
    # load the data
    df = pd.read_csv('train.csv', dtype={"project_id": str})
    print(df.shape)
    print(df["hours_spent"].describe())
    print(df.dtypes.value_counts())

    # split the data
    X = df.drop(columns=["hours_spent","log_hours","hours_bucket", "project_id"])
    Y = np.log1p(df["hours_spent"])

    # guess
    guess = np.expm1(Y.mean())
    full = np.full(len(df), guess)
    print(root_mean_squared_log_error(df["hours_spent"], full)) # about 0.96



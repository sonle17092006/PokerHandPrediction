"""
Data loading and preprocessing for Poker Hand Prediction.
"""
import numpy as np
import pandas as pd


def load_train_data(path=None):
    if path is None:
        from src.utils import get_project_root
        import os
        root = get_project_root()
        path = os.path.join(root, "data", "train.csv")

    cols = ["S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5", "CLASS"]
    df = pd.read_csv(path, header=None, names=cols)
    return df


def load_test_data(path=None):
    if path is None:
        from src.utils import get_project_root
        import os
        root = get_project_root()
        path = os.path.join(root, "data", "test.csv")

    cols = ["S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5"]
    df = pd.read_csv(path, header=None, names=cols)
    return df


def get_X_y(df):
    X = df[["S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5"]].values
    y = df["CLASS"].values
    return X, y

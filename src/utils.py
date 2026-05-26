"""
Utility functions for Poker Hand Prediction project.
"""
import os
import time
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)


def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data(filename="train.csv"):
    root = get_project_root()
    path = os.path.join(root, "data", filename)
    cols = ["S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5", "CLASS"]
    return pd.read_csv(path, header=None, names=cols)


def save_model(model, name):
    root = get_project_root()
    path = os.path.join(root, "models", f"{name}.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Model saved: {path}")


def load_model(name):
    root = get_project_root()
    path = os.path.join(root, "models", f"{name}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def save_results(results, filename):
    root = get_project_root()
    path = os.path.join(root, "results", filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved: {path}")


def evaluate_model(model, X, y, model_name="Model", cv=5):
    """Train + evaluate with StratifiedKFold CV."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    accs, f1_macro, f1_weighted, precs, recs = [], [], [], [], []
    trained_model = None
    total_time = 0.0

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        t0 = time.time()
        model.fit(X_tr, y_tr)
        elapsed = time.time() - t0
        total_time += elapsed

        y_pred = model.predict(X_val)
        accs.append(accuracy_score(y_val, y_pred))
        f1_macro.append(f1_score(y_val, y_pred, average="macro", zero_division=0))
        f1_weighted.append(f1_score(y_val, y_pred, average="weighted", zero_division=0))
        precs.append(precision_score(y_val, y_pred, average="weighted", zero_division=0))
        recs.append(recall_score(y_val, y_pred, average="weighted", zero_division=0))
        trained_model = model

    return {
        "model": trained_model,
        "model_name": model_name,
        "accuracy": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro": float(np.mean(f1_macro)),
        "f1_macro_std": float(np.std(f1_macro)),
        "f1_weighted": float(np.mean(f1_weighted)),
        "f1_weighted_std": float(np.std(f1_weighted)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "training_time_per_fold": total_time / cv,
        "classification_report": classification_report(y, trained_model.predict(X),
                                                      zero_division=0),
    }


def compare_benchmarks(b1, b2):
    """Create comparison table between two benchmarks."""
    rows = []
    models = set(b1.keys()) & set(b2.keys())
    for name in sorted(models):
        r1, r2 = b1[name], b2[name]
        rows.append({
            "Model": name,
            "Acc_B1": f"{r1['accuracy']:.6f}",
            "Acc_B2": f"{r2['accuracy']:.6f}",
            "Acc_Diff": f"{r2['accuracy'] - r1['accuracy']:+.6f}",
            "F1_B1": f"{r1['f1_weighted']:.6f}",
            "F1_B2": f"{r2['f1_weighted']:.6f}",
            "F1_Diff": f"{r2['f1_weighted'] - r1['f1_weighted']:+.6f}",
            "Time_B1_s": f"{r1['training_time_per_fold']:.4f}",
            "Time_B2_s": f"{r2['training_time_per_fold']:.4f}",
        })
    return pd.DataFrame(rows)


POKER_CLASS_NAMES = {
    0: "Nothing (0)",
    1: "One Pair (1)",
    2: "Two Pairs (2)",
    3: "Three of a Kind (3)",
    4: "Straight (4)",
    5: "Flush (5)",
    6: "Full House (6)",
    7: "Four of a Kind (7)",
    8: "Straight Flush (8)",
    9: "Royal Flush (9)",
}

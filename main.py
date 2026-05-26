"""
Main orchestration script for Poker Hand Prediction project.
Runs both benchmarks, trains transformers, and generates results.
"""
import os
import sys
import time
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_preprocessing import load_train_data, load_test_data, get_X_y
from feature_engineering import engineer_features
from models import (get_vanilla_models, get_tuned_models,
                    TransformerSmall, TransformerMedium, TransformerBig,
                    train_transformer, evaluate_transformer, predict_transformer)
from utils import (evaluate_model, save_model, save_results,
                   get_project_root, POKER_CLASS_NAMES)

PROJECT_ROOT = get_project_root()
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ============================================================
# CLI ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Poker Hand Prediction - Main Orchestration Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "fast", "lite", "full"],
        default="lite",
        help="Run mode. smoke=quick sanity (tiny data), fast=very quick benchmark, "
             "lite=balanced practical run (recommended), full=original heavy experiment"
    )
    parser.add_argument("--cv", type=int, default=None, help="Number of CV folds (overrides mode default)")
    parser.add_argument("--epochs", type=int, default=None, help="Transformer epochs (overrides mode default)")
    parser.add_argument("--subset", type=int, default=None,
                        help="Use only the first N training samples (for quick experiments / debugging)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Force device")
    parser.add_argument("--skip-transformers", action="store_true",
                        help="Skip all transformer training (much faster)")
    parser.add_argument("--no-eda", action="store_true", help="Skip EDA plots generation")
    parser.add_argument("--skip-heavy", action="store_true",
                        help="Skip the heaviest classical models (SVM_rbf, SVM_poly) for speed")
    return parser.parse_args()


args = parse_args()

# Resolve device
if args.device == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    DEVICE = args.device

# Mode-based defaults (sane, practical values)
if args.mode == "smoke":
    CV = args.cv or 2
    TF_EPOCHS = args.epochs or 8
    SUBSET = args.subset or 3000
    RUN_TRANSFORMERS = not args.skip_transformers
    RUN_EDA = not args.no_eda
    RUN_HEAVY_MODELS = False
    BATCH_SIZE_TF = 256
elif args.mode == "fast":
    CV = args.cv or 2
    TF_EPOCHS = args.epochs or 15
    SUBSET = args.subset or 8000
    RUN_TRANSFORMERS = not args.skip_transformers
    RUN_EDA = not args.no_eda
    RUN_HEAVY_MODELS = not args.skip_heavy
    BATCH_SIZE_TF = 512
elif args.mode == "lite":
    CV = args.cv or 3
    TF_EPOCHS = args.epochs or 25
    SUBSET = args.subset or None  # use all data
    RUN_TRANSFORMERS = not args.skip_transformers
    RUN_EDA = not args.no_eda
    RUN_HEAVY_MODELS = not args.skip_heavy
    BATCH_SIZE_TF = 512
else:  # full
    CV = args.cv or 5
    TF_EPOCHS = args.epochs or 50
    SUBSET = args.subset or None
    RUN_TRANSFORMERS = not args.skip_transformers
    RUN_EDA = not args.no_eda
    RUN_HEAVY_MODELS = not args.skip_heavy
    BATCH_SIZE_TF = 512

print(f"\n{'='*70}")
print(f"  POKER HAND PREDICTION - MAIN ORCHESTRATION")
print(f"{'='*70}")
print(f"  Mode: {args.mode.upper()}")
print(f"  Device: {DEVICE}")
print(f"  CV folds: {CV}")
print(f"  Transformer epochs: {TF_EPOCHS}")
print(f"  Subset: {SUBSET if SUBSET else 'full data'}")
print(f"  Run transformers: {RUN_TRANSFORMERS}")
print(f"  Run EDA: {RUN_EDA}")
print(f"  Run heavy classical models: {RUN_HEAVY_MODELS}")
print(f"  Project root: {PROJECT_ROOT}")
print(f"{'='*70}\n")


# ============================================================
# STEP 1: LOAD DATA
# ============================================================
print("\n[STEP 1] Loading data...")
t0 = time.time()
df_train = load_train_data()
df_test = load_test_data()

# Apply subset for fast/smoke/debug runs
# Use stratified sampling so rare classes (7,8,9) are still present even in small subsets
if SUBSET is not None and SUBSET < len(df_train):
    from sklearn.model_selection import train_test_split
    df_train, _ = train_test_split(
        df_train,
        train_size=SUBSET,
        stratify=df_train["CLASS"],
        random_state=42
    )
    df_train = df_train.reset_index(drop=True)
    print(f"  *** SUBSET MODE: using stratified sample of {len(df_train)} rows (preserves class distribution) ***")

# Safety check: warn if any class disappeared (can still happen with tiny subsets)
class_counts_check = df_train["CLASS"].value_counts()
missing = set(range(10)) - set(class_counts_check.index)
if missing:
    print(f"  [WARNING] After subset, the following classes have ZERO samples: {sorted(missing)}. "
          "Some models (esp. XGBoost/LightGBM) may fail in CV. Consider larger --subset.")

print(f"  Train shape: {df_train.shape}")
print(f"  Test shape: {df_test.shape}")
print(f"  Load time: {time.time()-t0:.2f}s")

# ============================================================
# STEP 2: BENCHMARK 1 - VANILLA BASELINE
# ============================================================
print(f"\n{'='*70}")
print("[STEP 2] BENCHMARK 1: Vanilla Baseline (Raw 10 columns)")
print(f"{'='*70}")

X_vanilla, y = get_X_y(df_train)
print(f"  X shape: {X_vanilla.shape}")
print(f"  Class distribution:\n{pd.Series(y).value_counts().sort_index()}")

vanilla_models = get_vanilla_models()
vanilla_results = {}
vanilla_transformer_results = {}

print(f"\n  Training {len(vanilla_models)} classical models with {CV}-fold CV...")
for name, model in tqdm(vanilla_models.items(), desc="Vanilla Models"):
    result = evaluate_model(model, X_vanilla, y, model_name=name, cv=CV)
    vanilla_results[name] = result
    print(f"  {name}: Acc={result['accuracy']:.6f} | F1={result['f1_weighted']:.6f} | "
          f"Time={result['training_time_per_fold']:.4f}s/fold")

# Transformer Small (Vanilla) - only if enabled
if RUN_TRANSFORMERS:
    print(f"\n  Training Transformer Small (Vanilla, {CV} folds, {TF_EPOCHS} epochs)...")
    from sklearn.model_selection import StratifiedKFold

    t0 = time.time()
    skf = StratifiedKFold(n_splits=CV, shuffle=True, random_state=42)
    tf_accs, tf_f1_macro, tf_f1_weighted, tf_precs, tf_recs = [], [], [], [], []

    # Compute class weights for imbalanced data
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    cw = compute_class_weight("balanced", classes=classes, y=y)
    cw_dict = {i: w for i, w in enumerate(cw)}
    cw_array = np.array([cw_dict[i] for i in range(len(cw_dict))])

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_vanilla, y)):
        X_tr, X_val = X_vanilla[train_idx], X_vanilla[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        tf_model = TransformerSmall(num_classes=10, num_features=10).to(DEVICE)
        tf_model = train_transformer(tf_model, X_tr, y_tr, epochs=TF_EPOCHS, batch_size=BATCH_SIZE_TF,
                                      lr=1e-3, class_weights=cw_array, scheduler=True,
                                      early_stopping_patience=4)
        preds, labels, fold_metrics = evaluate_transformer(tf_model, X_val, y_val, device=DEVICE)
        tf_accs.append(fold_metrics["accuracy"])
        tf_f1_macro.append(fold_metrics["f1_macro"])
        tf_f1_weighted.append(fold_metrics["f1_weighted"])
        tf_precs.append(fold_metrics["precision"])
        tf_recs.append(fold_metrics["recall"])
        print(f"  Fold {fold+1}: Acc={fold_metrics['accuracy']:.6f} | F1={fold_metrics['f1_weighted']:.6f}")

    vanilla_transformer_results["TransformerSmall"] = {
        "accuracy": float(np.mean(tf_accs)),
        "accuracy_std": float(np.std(tf_accs)),
        "f1_weighted": float(np.mean(tf_f1_weighted)),
        "f1_macro": float(np.mean(tf_f1_macro)),
        "precision": float(np.mean(tf_precs)),
        "recall": float(np.mean(tf_recs)),
        "training_time_per_fold": (time.time() - t0) / CV,
    }
else:
    print("\n  [SKIPPED] Vanilla Transformer (RUN_TRANSFORMERS=False)")
    cw_array = np.ones(10)  # dummy for later use in FE stage

# Save vanilla results
save_results({k: {kk: vv for kk, vv in v.items() if kk != "model" and kk != "classification_report"}
              for k, v in vanilla_results.items()}, "benchmark1_vanilla.json")


# ============================================================
# STEP 3: EDA (gated - can be expensive on huge runs)
# ============================================================
if RUN_EDA:
    print(f"\n{'='*70}")
    print("[STEP 3] Exploratory Data Analysis")
    print(f"{'='*70}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Poker Hand Prediction - EDA", fontsize=16, fontweight="bold")

    # Class distribution
    ax = axes[0, 0]
    class_counts = pd.Series(y).value_counts().sort_index()
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    bars = ax.bar(class_counts.index, class_counts.values, color=colors[class_counts.index])
    ax.set_xlabel("Poker Hand Class")
    ax.set_ylabel("Count")
    ax.set_title("Class Distribution (Training Set)")
    class_labels = [f"{i}: {POKER_CLASS_NAMES.get(i, 'Unknown')}" for i in class_counts.index]
    ax.set_xticks(class_counts.index)
    ax.set_xticklabels([l.split("(")[0].strip() for l in class_labels], rotation=45, ha="right")
    for bar, count in zip(bars, class_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f"{count:,}", ha="center", va="bottom", fontsize=8)

    # Percentage distribution
    ax = axes[0, 1]
    total = len(y)
    percents = class_counts / total * 100
    wedges, texts, autotexts = ax.pie(class_counts.values, labels=None, autopct="%1.1f%%",
                                        colors=colors[class_counts.index], pctdistance=0.75)
    ax.set_title("Class Distribution (%)\nTraining Set")
    ax.legend(wedges, [f"Class {i}" for i in class_counts.index],
              title="Classes", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=8)

    # Suit distribution
    ax = axes[0, 2]
    all_suits = df_train[["S1", "S2", "S3", "S4", "S5"]].values.flatten()
    pd.Series(all_suits).value_counts().sort_index().plot(kind="bar", ax=ax, color=["red", "blue", "green", "black"])
    ax.set_xlabel("Suit")
    ax.set_ylabel("Count")
    ax.set_title("Suit Distribution")
    ax.set_xticklabels(["S1", "S2", "S3", "S4", "S5"], rotation=0)

    # Card rank distribution
    ax = axes[1, 0]
    all_ranks = df_train[["C1", "C2", "C3", "C4", "C5"]].values.flatten()
    pd.Series(all_ranks).value_counts().sort_index().plot(kind="bar", ax=ax, color="steelblue")
    ax.set_xlabel("Card Rank (1=Ace, 13=King)")
    ax.set_ylabel("Count")
    ax.set_title("Card Rank Distribution")
    rank_labels = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
    ax.set_xticklabels(rank_labels, rotation=0)

    # Unique ranks per hand vs class
    ax = axes[1, 1]
    df_train_temp = df_train.copy()
    df_train_temp["unique_ranks"] = df_train_temp[["C1", "C2", "C3", "C4", "C5"]].apply(
        lambda x: len(set(x)), axis=1)
    for cls in sorted(df_train_temp["CLASS"].unique()):
        subset = df_train_temp[df_train_temp["CLASS"] == cls]["unique_ranks"]
        ax.hist(subset, alpha=0.5, label=f"Class {cls}", bins=range(1, 7))
    ax.set_xlabel("Number of Unique Ranks")
    ax.set_ylabel("Count")
    ax.set_title("Unique Ranks by Class")
    ax.legend(fontsize=7, ncol=2)

    # Heatmap: Class vs unique_ranks vs is_flush
    ax = axes[1, 2]
    df_train_temp["is_flush"] = (df_train_temp[["S1", "S2", "S3", "S4", "S5"]].nunique(axis=1) == 1).astype(int)
    cross = pd.crosstab(df_train_temp["CLASS"], df_train_temp["is_flush"])
    sns.heatmap(cross, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_xlabel("Is Flush")
    ax.set_ylabel("Class")
    ax.set_title("Flush vs Class")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_plots.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  EDA plots saved: results/eda_plots.png")

    # Save EDA stats
    eda_stats = {
        "train_samples": len(df_train),
        "test_samples": len(df_test),
        "class_counts": {int(k): int(v) for k, v in class_counts.items()},
        "class_percentages": {int(k): float(v) for k, v in percents.items()},
        "imbalance_ratio_max_min": float(class_counts.max() / class_counts.min()),
        "most_common_class": int(class_counts.idxmax()),
        "least_common_class": int(class_counts.idxmin()),
    }
    save_results(eda_stats, "eda_stats.json")
else:
    print("\n  [SKIPPED] EDA (RUN_EDA=False)")
    # Still compute minimal stats needed by later steps
    class_counts = pd.Series(y).value_counts().sort_index()
    percents = class_counts / len(y) * 100


# ============================================================
# STEP 4: FEATURE ENGINEERING
# ============================================================
print(f"\n{'='*70}")
print("[STEP 4] Feature Engineering")
print(f"{'='*70}")

t0 = time.time()
df_train_fe = engineer_features(df_train)
df_test_fe = engineer_features(df_test)
print(f"  FE time: {time.time()-t0:.2f}s")
print(f"  New features: {df_train_fe.shape[1] - 11} (total: {df_train_fe.shape[1]})")

# Feature list
feature_cols = [c for c in df_train_fe.columns if c != "CLASS"]

# Sanitize to float — some engineered features can come out as object dtype (strings, etc.)
X_fe = df_train_fe[feature_cols].astype(float).values
y_fe = df_train_fe["CLASS"].values
print(f"  Feature matrix shape: {X_fe.shape}")
print(f"  Features: {feature_cols[:10]}... ({len(feature_cols)} total)")

# ============================================================
# STEP 5: BENCHMARK 2 - WITH FEATURE ENGINEERING
# ============================================================
print(f"\n{'='*70}")
print("[STEP 5] BENCHMARK 2: With Feature Engineering")
print(f"{'='*70}")

tuned_models = get_tuned_models()

# Filter heavy models in fast/smoke modes
if not RUN_HEAVY_MODELS:
    heavy = {"SVM_rbf", "SVM_poly"}
    tuned_models = {k: v for k, v in tuned_models.items() if k not in heavy}
    print(f"  [Filtered] Skipped heavy models: {heavy}")

bench2_results = {}

print(f"\n  Training {len(tuned_models)} tuned models with {CV}-fold CV...")
for name, model in tqdm(tuned_models.items(), desc="FE Models"):
    result = evaluate_model(model, X_fe, y_fe, model_name=name, cv=CV)
    bench2_results[name] = result
    print(f"  {name}: Acc={result['accuracy']:.6f} | F1={result['f1_weighted']:.6f} | "
          f"Time={result['training_time_per_fold']:.4f}s/fold")

# Train transformers with FE data (only if enabled)
transformer_bench2 = {}
if RUN_TRANSFORMERS:
    transformer_configs = [
        ("TransformerSmall",  TF_EPOCHS, BATCH_SIZE_TF, 1e-3),
        ("TransformerMedium", max(15, TF_EPOCHS - 5), max(128, BATCH_SIZE_TF // 2), 5e-4),
        ("TransformerBig",    max(12, TF_EPOCHS - 10), max(64, BATCH_SIZE_TF // 4), 3e-4),
    ]

    for tf_name, epochs, bs, lr in transformer_configs:
        print(f"\n  Training {tf_name} (FE, {epochs} epochs, batch={bs})...")
        t0 = time.time()

        tf_accs, tf_f1s, tf_prec, tf_rec = [], [], [], []
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_fe, y_fe)):
            X_tr, X_val = X_fe[train_idx], X_fe[val_idx]
            y_tr, y_val = y_fe[train_idx], y_fe[val_idx]

            model = globals()[tf_name](num_classes=10, num_features=len(feature_cols)).to(DEVICE)
            model = train_transformer(model, X_tr, y_tr, epochs=epochs,
                                       batch_size=bs, lr=lr,
                                       class_weights=cw_array, scheduler=True,
                                       early_stopping_patience=5)
            preds, labels, fold_metrics = evaluate_transformer(model, X_val, y_val, device=DEVICE)
            tf_accs.append(fold_metrics["accuracy"])
            tf_f1s.append(fold_metrics["f1_weighted"])
            tf_prec.append(fold_metrics["precision"])
            tf_rec.append(fold_metrics["recall"])
            print(f"  Fold {fold+1}: Acc={fold_metrics['accuracy']:.6f} | F1={fold_metrics['f1_weighted']:.6f}")

        elapsed = time.time() - t0
        transformer_bench2[tf_name] = {
            "accuracy": float(np.mean(tf_accs)),
            "accuracy_std": float(np.std(tf_accs)),
            "f1_weighted": float(np.mean(tf_f1s)),
            "f1_weighted_std": float(np.std(tf_f1s)),
            "f1_macro": float(np.mean(tf_f1s)),
            "precision": float(np.mean(tf_prec)),
            "recall": float(np.mean(tf_rec)),
            "training_time_per_fold": elapsed / CV,
            "epochs": epochs,
            "batch_size": bs,
            "learning_rate": lr,
        }
        print(f"  {tf_name} Avg: Acc={np.mean(tf_accs):.6f} | F1={np.mean(tf_f1s):.6f} | "
              f"Time={elapsed/CV:.4f}s/fold")
else:
    print("\n  [SKIPPED] All transformers (RUN_TRANSFORMERS=False)")

# Save benchmark 2 results
save_results({k: {kk: vv for kk, vv in v.items() if kk not in ["model", "classification_report"]}
              for k, v in bench2_results.items()}, "benchmark2_fe.json")


# ============================================================
# STEP 6: COMPARISON BENCHMARK 1 vs BENCHMARK 2
# ============================================================
print(f"\n{'='*70}")
print("[STEP 6] Benchmark Comparison: B1 vs B2")
print(f"{'='*70}")

# Build comparison DataFrame
all_models = list(set(list(vanilla_results.keys()) + list(bench2_results.keys())))
comparison_data = []

for name in sorted(all_models):
    r1 = vanilla_results.get(name, {})
    r2 = bench2_results.get(name, {})
    tf2 = transformer_bench2.get(name, {})

    acc1 = r1.get("accuracy", 0)
    acc2 = r2.get("accuracy", 0)
    f1_1 = r1.get("f1_weighted", 0)
    f1_2 = r2.get("f1_weighted", 0)
    time1 = r1.get("training_time_per_fold", 0)
    time2 = r2.get("training_time_per_fold", 0)

    comparison_data.append({
        "Model": name,
        "B1_Acc": acc1,
        "B2_Acc": acc2,
        "Acc_Diff": acc2 - acc1,
        "B1_F1": f1_1,
        "B2_F1": f1_2,
        "F1_Diff": f1_2 - f1_1,
        "B1_Time": time1,
        "B2_Time": time2,
    })

# Add transformers
for tf_name, tf_res in transformer_bench2.items():
    comparison_data.append({
        "Model": tf_name,
        "B1_Acc": 0.0,
        "B2_Acc": tf_res["accuracy"],
        "Acc_Diff": tf_res["accuracy"],
        "B1_F1": 0.0,
        "B2_F1": tf_res.get("f1_weighted", 0),
        "F1_Diff": tf_res.get("f1_weighted", 0),
        "B1_Time": 0.0,
        "B2_Time": tf_res["training_time_per_fold"],
    })

comparison_df = pd.DataFrame(comparison_data).sort_values("B2_Acc", ascending=False)
print("\n" + comparison_df.to_string(index=False))
comparison_df.to_csv(os.path.join(RESULTS_DIR, "benchmark_comparison.csv"), index=False)
save_results(comparison_df.to_dict(orient="records"), "benchmark_comparison.json")

# Plot comparison
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Benchmark Comparison: Vanilla (B1) vs Feature Engineering (B2)", fontsize=14, fontweight="bold")

# Accuracy comparison
ax = axes[0]
models_sorted = comparison_df.sort_values("B2_Acc", ascending=True)
y_pos = range(len(models_sorted))
colors = ["#e74c3c" if m.startswith("Transformer") else "#3498db"
          for m in models_sorted["Model"]]
bars = ax.barh(y_pos, models_sorted["B2_Acc"], color=colors, alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(models_sorted["Model"], fontsize=9)
ax.set_xlabel("Accuracy")
ax.set_title("Accuracy (Benchmark 2)")
ax.set_xlim(0.0, 1.05)
for i, (v, name) in enumerate(zip(models_sorted["B2_Acc"], models_sorted["Model"])):
    ax.text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=8)

# B1 vs B2 accuracy
ax = axes[1]
models_both = comparison_df[comparison_df["B1_Acc"] > 0].sort_values("B2_Acc", ascending=True)
x_pos = range(len(models_both))
w = 0.35
ax.bar([p - w/2 for p in x_pos], models_both["B1_Acc"], w, label="B1 (Vanilla)", color="#e74c3c", alpha=0.8)
ax.bar([p + w/2 for p in x_pos], models_both["B2_Acc"], w, label="B2 (FE)", color="#2ecc71", alpha=0.8)
ax.set_xticks(x_pos)
ax.set_xticklabels(models_both["Model"], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Accuracy")
ax.set_title("B1 vs B2 Accuracy")
ax.legend(fontsize=8)
ax.set_ylim(0.0, 1.05)

# Training time
ax = axes[2]
time_df = comparison_df[comparison_df["B2_Time"] > 0].sort_values("B2_Time", ascending=True)
ax.barh(range(len(time_df)), time_df["B2_Time"], color="#9b59b6", alpha=0.8)
ax.set_yticks(range(len(time_df)))
ax.set_yticklabels(time_df["Model"], fontsize=9)
ax.set_xlabel("Training Time per Fold (s)")
ax.set_title("Training Time (Benchmark 2)")
for i, v in enumerate(time_df["B2_Time"]):
    ax.text(v + max(time_df["B2_Time"]) * 0.01, i, f"{v:.3f}s", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "benchmark_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n  Comparison saved: results/benchmark_comparison.png")


# ============================================================
# STEP 7: TRAIN FINAL BEST MODEL (gated for fast modes)
# ============================================================
print(f"\n{'='*70}")
print("[STEP 7] Final Model Training")
print(f"{'='*70}")

# Find best non-transformer model (always exists)
best_bench2_model_name = max(
    [(k, v["accuracy"]) for k, v in bench2_results.items()],
    key=lambda x: x[1]
)[0]
best_bench2_acc = bench2_results[best_bench2_model_name]["accuracy"]

print(f"  Best classical model: {best_bench2_model_name} (Acc={best_bench2_acc:.6f})")

final_tf = None
best_tf_name = None
best_tf_acc = 0.0

if RUN_TRANSFORMERS and transformer_bench2:
    best_tf_name = max(transformer_bench2.items(), key=lambda x: x[1]["accuracy"])[0]
    best_tf_acc = transformer_bench2[best_tf_name]["accuracy"]
    print(f"  Best transformer: {best_tf_name} (Acc={best_tf_acc:.6f})")

    # Only do the expensive full final training in "lite" or "full" mode
    if args.mode in ("lite", "full"):
        print(f"\n  Training Final {best_tf_name} on full training data...")
        t0 = time.time()
        final_tf = globals()[best_tf_name](num_classes=10, num_features=len(feature_cols)).to(DEVICE)
        final_tf = train_transformer(
            final_tf, X_fe, y_fe,
            epochs=max(30, TF_EPOCHS),
            batch_size=128,
            lr=3e-4,
            class_weights=cw_array,
            scheduler=True,
            early_stopping_patience=8
        )
        elapsed = time.time() - t0
        print(f"  Final TF training time: {elapsed:.2f}s")

        torch.save(final_tf.state_dict(), os.path.join(MODELS_DIR, f"{best_tf_name.lower()}_final.pt"))
        print(f"  Saved: models/{best_tf_name.lower()}_final.pt")
    else:
        print(f"\n  [SKIPPED] Full final transformer training (mode={args.mode})")
else:
    print("  [INFO] No transformer results available (transformers were skipped)")

# Always save the best classical model
best_clf = bench2_results[best_bench2_model_name]["model"]
import pickle
with open(os.path.join(MODELS_DIR, f"{best_bench2_model_name}.pkl"), "wb") as f:
    pickle.dump(best_clf, f)
print(f"  Saved: models/{best_bench2_model_name}.pkl")


# ============================================================
# STEP 8: PREDICT ON TEST DATA
# ============================================================
print(f"\n{'='*70}")
print("[STEP 8] Predicting on Test Data")
print(f"{'='*70}")

X_test_fe = df_test_fe[feature_cols].astype(float).values
print(f"  Test FE shape: {X_test_fe.shape}")

tf_preds = None
clf_preds = None

# Predict with best transformer if we have a final model
if final_tf is not None:
    print(f"\n  Predicting with final transformer on test set...")
    t0 = time.time()
    tf_preds = predict_transformer(final_tf, X_test_fe, device=DEVICE, batch_size=4096)
    tf_time = time.time() - t0
    print(f"  Final transformer prediction time: {tf_time:.2f}s")
else:
    print("  [SKIPPED] Transformer test predictions (no final TF model trained)")

# Always predict with best classical model
print(f"  Predicting with {best_bench2_model_name} on test set...")
t0 = time.time()
clf_preds = best_clf.predict(X_test_fe)
clf_time = time.time() - t0
print(f"  {best_bench2_model_name} prediction time: {clf_time:.2f}s")

# Save predictions (whatever we have)
pred_df = pd.DataFrame()
if tf_preds is not None:
    pred_df["Transformer"] = tf_preds
pred_df[best_bench2_model_name] = clf_preds

# Simple ensemble: prefer transformer when available, else classical
if tf_preds is not None:
    # When they agree use that; when they disagree prefer the transformer (stronger model)
    ensemble_preds = np.where(tf_preds == clf_preds, tf_preds, tf_preds)
    pred_df["Ensemble"] = ensemble_preds
    print("  Ensemble: Transformer as primary (disagreements resolved to TF)")
else:
    pred_df["Ensemble"] = clf_preds
    print("  Ensemble: Using classical model only")

pred_df.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)
print(f"  Predictions saved: results/test_predictions.csv")


# ============================================================
# STEP 9: GENERATE FINAL REPORT (mode-aware & honest)
# ============================================================
print(f"\n{'='*70}")
print("[STEP 9] Generating Final Report")
print(f"{'='*70}")

# Determine actual best model for the report (honest, not hardcoded)
actual_best_name = best_bench2_model_name
actual_best_acc = best_bench2_acc
actual_best_is_tf = False

if RUN_TRANSFORMERS and transformer_bench2:
    best_tf_entry = max(transformer_bench2.items(), key=lambda x: x[1]["accuracy"])
    if best_tf_entry[1]["accuracy"] > best_bench2_acc:
        actual_best_name = best_tf_entry[0]
        actual_best_acc = best_tf_entry[1]["accuracy"]
        actual_best_is_tf = True

report = {
    "project": "Poker Hand Prediction",
    "run_config": {
        "mode": args.mode,
        "cv_folds": CV,
        "transformer_epochs": TF_EPOCHS if RUN_TRANSFORMERS else 0,
        "subset_used": SUBSET,
        "transformers_enabled": RUN_TRANSFORMERS,
        "eda_enabled": RUN_EDA,
    },
    "dataset": {
        "train_samples": len(df_train),
        "test_samples": len(df_test),
        "features_raw": 10,
        "features_engineered": len(feature_cols),
    },
    "benchmark1_vanilla": {
        k: {kk: vv for kk, vv in v.items()
           if kk not in ["model", "classification_report"]}
        for k, v in vanilla_results.items()
    },
    "benchmark2_fe": {
        k: {kk: vv for kk, vv in v.items()
           if kk not in ["model", "classification_report"]}
        for k, v in bench2_results.items()
    },
    "transformers_bench2": transformer_bench2,
    "comparison": comparison_df.to_dict(orient="records"),
    "best_model": {
        "name": actual_best_name,
        "accuracy": actual_best_acc,
        "is_transformer": actual_best_is_tf,
    },
    "best_classical": {
        "name": best_bench2_model_name,
        "accuracy": best_bench2_acc,
        "f1_weighted": bench2_results[best_bench2_model_name]["f1_weighted"],
        "training_time_per_fold": bench2_results[best_bench2_model_name]["training_time_per_fold"],
    },
    "predictions": {
        "predicted_class_distribution": {
            str(k): int(v) for k, v in pd.Series(clf_preds if tf_preds is None else tf_preds).value_counts().sort_index().items()
        },
    },
    "summary": {
        "total_models_tested": len(vanilla_results) + len(bench2_results) + len(transformer_bench2),
        "best_overall_model": actual_best_name,
        "best_overall_accuracy": float(actual_best_acc),
        "run_mode": args.mode,
    }
}

save_results(report, "final_report.json")

# Honest final summary
print(f"\n{'='*70}")
print("FINAL SUMMARY")
print(f"{'='*70}")
print(f"\n  Dataset:")
print(f"    Train: {len(df_train):,} samples")
print(f"    Test:  {len(df_test):,} samples")
print(f"    Raw features: 10 | Engineered features: {len(feature_cols)}")
print(f"\n  Best Model: {actual_best_name}")
print(f"    Accuracy: {actual_best_acc:.6f}")
if actual_best_is_tf and actual_best_name in transformer_bench2:
    tf_info = transformer_bench2[actual_best_name]
    print(f"    F1-Weighted: {tf_info.get('f1_weighted', 0):.6f}")
    print(f"    Training Time: {tf_info['training_time_per_fold']:.4f}s/fold")
print(f"\n  Best Classical: {best_bench2_model_name}")
print(f"    Accuracy: {best_bench2_acc:.6f}")
print(f"\n  Files saved:")
print(f"    results/final_report.json")
print(f"    results/benchmark_comparison.csv")
print(f"    results/eda_plots.png")
print(f"    results/benchmark_comparison.png")
if actual_best_is_tf and actual_best_name:
    print(f"    models/{actual_best_name.lower()}_final.pt (only in lite/full mode)")
print(f"    models/{best_bench2_model_name}.pkl")
print(f"{'='*70}")
print("DONE!")

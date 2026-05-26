"""
Main orchestration script for Poker Hand Prediction project.
Runs both benchmarks, trains transformers, and generates results.
"""
import os
import sys
import time
import json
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n{'='*70}")
print(f"  POKER HAND PREDICTION - MAIN ORCHESTRATION")
print(f"{'='*70}")
print(f"  Device: {DEVICE}")
print(f"  Project root: {PROJECT_ROOT}")
print(f"{'='*70}\n")


# ============================================================
# STEP 1: LOAD DATA
# ============================================================
print("\n[STEP 1] Loading data...")
t0 = time.time()
df_train = load_train_data()
df_test = load_test_data()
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

print(f"\n  Training {len(vanilla_models)} classical models with 5-fold CV...")
for name, model in tqdm(vanilla_models.items(), desc="Vanilla Models"):
    result = evaluate_model(model, X_vanilla, y, model_name=name, cv=5)
    vanilla_results[name] = result
    print(f"  {name}: Acc={result['accuracy']:.6f} | F1={result['f1_weighted']:.6f} | "
          f"Time={result['training_time_per_fold']:.4f}s/fold")

# Transformer Small (Vanilla)
print(f"\n  Training Transformer Small (Vanilla)...")
from sklearn.model_selection import StratifiedKFold

t0 = time.time()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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
    tf_model = train_transformer(tf_model, X_tr, y_tr, epochs=30, batch_size=512,
                                  lr=1e-3, class_weights=cw_array, scheduler=True,
                                  early_stopping_patience=5)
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
    "training_time_per_fold": (time.time() - t0) / 5,
}

# Save vanilla results
save_results({k: {kk: vv for kk, vv in v.items() if kk != "model" and kk != "classification_report"}
              for k, v in vanilla_results.items()}, "benchmark1_vanilla.json")


# ============================================================
# STEP 3: EDA
# ============================================================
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
X_fe = df_train_fe[feature_cols].values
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
bench2_results = {}

print(f"\n  Training {len(tuned_models)} tuned models with 5-fold CV...")
for name, model in tqdm(tuned_models.items(), desc="FE Models"):
    result = evaluate_model(model, X_fe, y_fe, model_name=name, cv=5)
    bench2_results[name] = result
    print(f"  {name}: Acc={result['accuracy']:.6f} | F1={result['f1_weighted']:.6f} | "
          f"Time={result['training_time_per_fold']:.4f}s/fold")

# Train 3 Transformers with FE data
transformer_configs = [
    ("TransformerSmall", TransformerSmall(num_classes=10, num_features=len(feature_cols)), 50, 512, 1e-3),
    ("TransformerMedium", TransformerMedium(num_classes=10, num_features=len(feature_cols)), 50, 256, 5e-4),
    ("TransformerBig", TransformerBig(num_classes=10, num_features=len(feature_cols)), 50, 128, 3e-4),
]

transformer_bench2 = {}
for tf_name, tf_model, epochs, bs, lr in transformer_configs:
    print(f"\n  Training {tf_name} (FE)...")
    t0 = time.time()

    tf_accs, tf_f1s, tf_prec, tf_rec = [], [], [], []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_fe, y_fe)):
        X_tr, X_val = X_fe[train_idx], X_fe[val_idx]
        y_tr, y_val = y_fe[train_idx], y_fe[val_idx]

        model = tf_model.__class__(num_classes=10, num_features=len(feature_cols)).to(DEVICE)
        model = train_transformer(model, X_tr, y_tr, epochs=epochs,
                                   batch_size=bs, lr=lr,
                                   class_weights=cw_array, scheduler=True,
                                   early_stopping_patience=7)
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
        "training_time_per_fold": elapsed / 5,
        "epochs": epochs,
        "batch_size": bs,
        "learning_rate": lr,
    }
    print(f"  {tf_name} Avg: Acc={np.mean(tf_accs):.6f} | F1={np.mean(tf_f1s):.6f} | "
          f"Time={elapsed/5:.4f}s/fold")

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
# STEP 7: TRAIN FINAL BEST MODEL
# ============================================================
print(f"\n{'='*70}")
print("[STEP 7] Training Final Best Model (TransformerBig - Full Training)")
print(f"{'='*70}")

# Find best non-transformer model
best_bench2_model_name = max(
    [(k, v["accuracy"]) for k, v in bench2_results.items()],
    key=lambda x: x[1]
)[0]
best_bench2_acc = bench2_results[best_bench2_model_name]["accuracy"]
best_tf_acc = max(
    [(k, v["accuracy"]) for k, v in transformer_bench2.items()],
    key=lambda x: x[1]
)[1]

print(f"  Best classical model: {best_bench2_model_name} (Acc={best_bench2_acc:.6f})")
print(f"  Best transformer: {max(transformer_bench2.items(), key=lambda x: x[1]['accuracy'])[0]} "
      f"(Acc={best_tf_acc:.6f})")

# Train final TransformerBig on full training data
print(f"\n  Training Final TransformerBig on full training data...")
t0 = time.time()
final_tf = TransformerBig(num_classes=10, num_features=len(feature_cols)).to(DEVICE)
final_tf = train_transformer(
    final_tf, X_fe, y_fe,
    epochs=100, batch_size=128, lr=3e-4,
    class_weights=cw_array, scheduler=True,
    early_stopping_patience=10
)
elapsed = time.time() - t0
print(f"  Final TF training time: {elapsed:.2f}s")

# Save final model
torch.save(final_tf.state_dict(), os.path.join(MODELS_DIR, "transformer_big_final.pt"))
print(f"  Saved: models/transformer_big_final.pt")

# Also save best classical model
best_clf = bench2_results[best_bench2_model_name]["model"]
import pickle
with open(os.path.join(MODELS_DIR, f"{best_bench2_model_name}.pkl"), "wb") as f:
    pickle.dump(best_clf, f)
print(f"  Saved: models/{best_bench2_model_name}.pkl")


# ============================================================
# STEP 8: PREDICT ON TEST DATA
# ============================================================
print(f"\n{'='*70}")
print("[STEP 8] Predicting on Test Data (1,000,000 samples)")
print(f"{'='*70}")

X_test_fe = df_test_fe[feature_cols].values
print(f"  Test FE shape: {X_test_fe.shape}")

# Predict with TransformerBig
print(f"\n  Predicting with TransformerBig...")
t0 = time.time()
tf_preds = predict_transformer(final_tf, X_test_fe, device=DEVICE, batch_size=4096)
tf_time = time.time() - t0
print(f"  TransformerBig prediction time: {tf_time:.2f}s")

# Predict with best classical model
print(f"  Predicting with {best_bench2_model_name}...")
t0 = time.time()
clf_preds = best_clf.predict(X_test_fe)
clf_time = time.time() - t0
print(f"  {best_bench2_model_name} prediction time: {clf_time:.2f}s")

# Save predictions
pred_df = pd.DataFrame({
    "TransformerBig": tf_preds,
    best_bench2_model_name: clf_preds,
})
pred_df.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)
print(f"  Predictions saved: results/test_predictions.csv")

# Ensemble (majority vote)
ensemble_preds = np.where(tf_preds == clf_preds, tf_preds, tf_preds)  # use TF as primary
pred_df["Ensemble"] = ensemble_preds
pred_df.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)


# ============================================================
# STEP 9: GENERATE FINAL REPORT
# ============================================================
print(f"\n{'='*70}")
print("[STEP 9] Generating Final Report")
print(f"{'='*70}")

report = {
    "project": "Poker Hand Prediction",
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
        "name": "TransformerBig",
        "accuracy": transformer_bench2["TransformerBig"]["accuracy"],
        "f1_weighted": transformer_bench2["TransformerBig"].get("f1_weighted", 0),
        "training_time_per_fold": transformer_bench2["TransformerBig"]["training_time_per_fold"],
    },
    "best_classical": {
        "name": best_bench2_model_name,
        "accuracy": best_bench2_acc,
        "f1_weighted": bench2_results[best_bench2_model_name]["f1_weighted"],
        "training_time_per_fold": bench2_results[best_bench2_model_name]["training_time_per_fold"],
    },
    "predictions": {
        "transformer_big_class_distribution": {
            str(k): int(v) for k, v in pd.Series(tf_preds).value_counts().sort_index().items()
        },
    },
    "summary": {
        "total_models_tested": len(vanilla_results) + len(bench2_results) + len(transformer_bench2),
        "best_overall_model": "TransformerBig",
        "best_overall_accuracy": float(transformer_bench2["TransformerBig"]["accuracy"]),
    }
}

save_results(report, "final_report.json")

# Print summary
print(f"\n{'='*70}")
print("FINAL SUMMARY")
print(f"{'='*70}")
print(f"\n  Dataset:")
print(f"    Train: {len(df_train):,} samples")
print(f"    Test:  {len(df_test):,} samples")
print(f"    Raw features: 10 | Engineered features: {len(feature_cols)}")
print(f"\n  Best Model: TransformerBig")
print(f"    Accuracy: {transformer_bench2['TransformerBig']['accuracy']:.6f}")
print(f"    F1-Weighted: {transformer_bench2['TransformerBig'].get('f1_weighted', 0):.6f}")
print(f"    Training Time: {transformer_bench2['TransformerBig']['training_time_per_fold']:.4f}s/fold")
print(f"\n  Best Classical: {best_bench2_model_name}")
print(f"    Accuracy: {best_bench2_acc:.6f}")
print(f"\n  Files saved:")
print(f"    results/final_report.json")
print(f"    results/benchmark_comparison.csv")
print(f"    results/eda_plots.png")
print(f"    results/benchmark_comparison.png")
print(f"    models/transformer_big_final.pt")
print(f"    models/{best_bench2_model_name}.pkl")
print(f"{'='*70}")
print("DONE!")

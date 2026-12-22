import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix, hstack, load_npz
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("1. Loading text-only feature matrices and labels (v10 - 11 Classes)...", flush=True)
X_train_bow = load_npz("features/X_train_bow.npz").astype(np.float32)
X_val_bow = load_npz("features/X_val_bow.npz").astype(np.float32)
X_test_bow = load_npz("features/X_test_bow.npz").astype(np.float32)

X_train_tfidf = load_npz("features/X_train_tfidf.npz")
X_val_tfidf = load_npz("features/X_val_tfidf.npz")
X_test_tfidf = load_npz("features/X_test_tfidf.npz")

X_train_emb = np.load("features/X_train_emb.npy").astype(np.float32)
X_val_emb = np.load("features/X_val_emb.npy").astype(np.float32)
X_test_emb = np.load("features/X_test_emb.npy").astype(np.float32)

X_train_tfidf_emb = hstack([X_train_tfidf, csr_matrix(X_train_emb)]).tocsr()
X_val_tfidf_emb = hstack([X_val_tfidf, csr_matrix(X_val_emb)]).tocsr()
X_test_tfidf_emb = hstack([X_test_tfidf, csr_matrix(X_test_emb)]).tocsr()

datasets = {
    "BoW": (X_train_bow, X_val_bow, X_test_bow),
    "TF-IDF": (X_train_tfidf, X_val_tfidf, X_test_tfidf),
    "Dense Embeddings (MiniLM-Chunked)": (X_train_emb, X_val_emb, X_test_emb),
    "TF-IDF + Dense Embeddings": (X_train_tfidf_emb, X_val_tfidf_emb, X_test_tfidf_emb),
}

train_meta = pd.read_parquet("features/meta_train.parquet")
val_meta = pd.read_parquet("features/meta_val.parquet")
test_meta = pd.read_parquet("features/meta_test.parquet")

le = LabelEncoder()
y_train = le.fit_transform(train_meta["category"])
y_val = le.transform(val_meta["category"])
y_test = le.transform(test_meta["category"])
joblib.dump(le, "models/label_encoder.joblib")

print(f"Loaded {len(le.classes_)} classes | Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}", flush=True)


def get_models():
    return {
        "SVM (LinearSVC Balanced + Calibrated)": CalibratedClassifierCV(
            make_pipeline(
                MaxAbsScaler(),
                LinearSVC(C=0.8, class_weight="balanced", tol=1e-3, max_iter=3000, random_state=42),
            ),
            cv=3,
            method="sigmoid",
        ),
        "Logistic Regression (Balanced)": make_pipeline(
            MaxAbsScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42),
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "LightGBM (Balanced & Regularized)": LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=5,
            num_leaves=12,
            min_child_samples=25,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }


print("\n2. Training and evaluating classifiers on Validation set...", flush=True)
results_list = []
best_val_f1 = -1.0
best_model = None
best_model_name = ""
best_feature_name = ""

total_runs = len(datasets) * 4
current_run = 0

for feat_name, (X_tr, X_va, _) in datasets.items():
    print(f"\n==================== Feature Set: {feat_name} ====================", flush=True)
    for model_name, model in get_models().items():
        current_run += 1
        print(f"[{current_run}/{total_runs}] Training {model_name}...", end=" ", flush=True)

        start_t = time.time()
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_va)
        total_t = time.time() - start_t

        acc = accuracy_score(y_val, y_pred)
        bal_acc = balanced_accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_val, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        top3 = np.nan
        if hasattr(model, "predict_proba"):
            top3 = top_k_accuracy_score(y_val, model.predict_proba(X_va), k=3)

        print(
            f"Acc: {acc:.4f} | BalAcc: {bal_acc:.4f} | Macro F1: {f1:.4f} | Top-3: {top3:.4f} | Time: {total_t:.1f}s",
            flush=True,
        )

        results_list.append({
            "Feature_Set": feat_name,
            "Model": model_name,
            "Val_Accuracy": round(acc, 4),
            "Val_Balanced_Accuracy": round(bal_acc, 4),
            "Val_Macro_Precision": round(prec, 4),
            "Val_Macro_Recall": round(rec, 4),
            "Val_Macro_F1": round(f1, 4),
            "Val_Top3_Accuracy": round(float(top3), 4) if not np.isnan(top3) else None,
            "Train_Time_Sec": round(total_t, 2),
        })

        if f1 > best_val_f1:
            best_val_f1 = f1
            best_model = model
            best_model_name = model_name
            best_feature_name = feat_name

pd.DataFrame(results_list).sort_values(by="Val_Macro_F1", ascending=False).to_csv(
    "results/classification_validation_comparison.csv", index=False
)

print("\n===================================================", flush=True)
print(f"BEST MODEL ON VALIDATION: {best_model_name} [{best_feature_name}]", flush=True)
print(f"Validation Macro F1-Score: {best_val_f1:.4f}", flush=True)
print("===================================================", flush=True)

X_tr_best, X_va_best, X_te_best = datasets[best_feature_name]
for split_name, X_s, y_s in [("Train", X_tr_best, y_train), ("Val", X_va_best, y_val), ("Test", X_te_best, y_test)]:
    preds = best_model.predict(X_s)
    acc_s = accuracy_score(y_s, preds)
    bal_s = balanced_accuracy_score(y_s, preds)
    mf1_s = f1_score(y_s, preds, average="macro", zero_division=0)
    wf1_s = f1_score(y_s, preds, average="weighted", zero_division=0)
    extra = ""
    if hasattr(best_model, "predict_proba"):
        proba_s = best_model.predict_proba(X_s)
        extra = f" | Top-3: {top_k_accuracy_score(y_s, proba_s, k=3):.4f} | Top-5: {top_k_accuracy_score(y_s, proba_s, k=5):.4f}"
    print(f"{split_name:5s} -> Acc: {acc_s:.4f} | BalAcc: {bal_s:.4f} | Macro F1: {mf1_s:.4f} | Weighted F1: {wf1_s:.4f}{extra}", flush=True)

y_test_pred = best_model.predict(X_te_best)
test_top3 = test_top5 = None
if hasattr(best_model, "predict_proba"):
    y_test_proba = best_model.predict_proba(X_te_best)
    test_top3 = round(float(top_k_accuracy_score(y_test, y_test_proba, k=3)), 4)
    test_top5 = round(float(top_k_accuracy_score(y_test, y_test_proba, k=5)), 4)

joblib.dump(best_model, "models/best_classifier.joblib")

model_info = {
    "version": "v10",
    "architecture": "single_stage_11_classes",
    "best_model_name": best_model_name,
    "best_feature_name": best_feature_name,
    "n_classes": int(len(le.classes_)),
    "val_macro_f1": round(float(best_val_f1), 4),
    "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
    "test_balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_test_pred)), 4),
    "test_macro_f1": round(float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
    "test_weighted_f1": round(float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
    "test_top3_accuracy": test_top3,
    "test_top5_accuracy": test_top5,
}
with open("models/best_model_info.json", "w", encoding="utf-8") as f:
    json.dump(model_info, f, indent=2, ensure_ascii=False)

report_dict = classification_report(y_test, y_test_pred, target_names=le.classes_, output_dict=True, zero_division=0)
pd.DataFrame(report_dict).transpose().to_csv("results/test_classification_report.csv")

cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues", fmt="d", cbar=True, annot=True)
plt.title(f"v10 Confusion Matrix (11 Classes) - {best_model_name} ({best_feature_name})", fontsize=12)
plt.xlabel("Predicted Category", fontsize=11)
plt.ylabel("True Category", fontsize=11)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=200)
plt.close()

print("\nSaved best model -> models/best_classifier.joblib", flush=True)
print("Saved model info -> models/best_model_info.json", flush=True)
print("Saved results & plot -> results/", flush=True)

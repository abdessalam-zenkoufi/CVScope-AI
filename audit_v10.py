import json
import os
import re
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, load_npz
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    normalized_mutual_info_score,
    top_k_accuracy_score,
)
from sklearn.metrics.pairwise import cosine_similarity

OUTPUT_FILE = "v10_academic_audit.txt"
lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


log("=" * 80)
log("         ACADEMIC AUDIT REPORT — VERSION 10 (v10 — 11 CLASSES)")
log("=" * 80)

train_df = pd.read_parquet("train.parquet")
val_df = pd.read_parquet("val.parquet")
test_df = pd.read_parquet("test.parquet")

train_meta = pd.read_parquet("features/meta_train.parquet")
val_meta = pd.read_parquet("features/meta_val.parquet")
test_meta = pd.read_parquet("features/meta_test.parquet")

X_train_tfidf = load_npz("features/X_train_tfidf.npz")
X_test_tfidf = load_npz("features/X_test_tfidf.npz")

with open("models/best_model_info.json", "r", encoding="utf-8") as f:
    model_info = json.load(f)

best_feat = model_info["best_feature_name"]
best_clf = joblib.load("models/best_classifier.joblib")
le = joblib.load("models/label_encoder.joblib")
tfidf_vectorizer = joblib.load("features/tfidf_vectorizer.joblib")
scaler = joblib.load("features/scaler.joblib")
ridge_model = joblib.load("models/ridge_regressor.joblib")
category_centroids = joblib.load("features/category_centroids.joblib")


def load_split_matrix(split_name, feat_name):
    if feat_name == "BoW":
        return load_npz(f"features/X_{split_name}_bow.npz").astype(np.float32)
    if feat_name == "TF-IDF":
        return load_npz(f"features/X_{split_name}_tfidf.npz")
    if feat_name == "Dense Embeddings (MiniLM-Chunked)":
        return np.load(f"features/X_{split_name}_emb.npy").astype(np.float32)
    if feat_name == "TF-IDF + Dense Embeddings":
        return hstack([load_npz(f"features/X_{split_name}_tfidf.npz"), csr_matrix(np.load(f"features/X_{split_name}_emb.npy").astype(np.float32))]).tocsr()
    raise ValueError(f"Unknown feature set: {feat_name}")


y_train = le.transform(train_meta["category"])
y_val = le.transform(val_meta["category"])
y_test = le.transform(test_meta["category"])
n_classes = len(le.classes_)

log("\n[1] 6-LAYER CLEANING & CAP-300 AUDIT (v10)")
log("-" * 60)
if os.path.exists("resumes_raw.parquet"):
    log(f"Raw dataset rows: {len(pd.read_parquet('resumes_raw.parquet')):,}")
log(f"Clean balanced dataset rows: {len(train_df)+len(val_df)+len(test_df):,} ({n_classes} classes)")
log(f"Split -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

if os.path.exists("results/v10_cleaning_audit.csv"):
    log("\n--- Before vs After cleanlab vs After Cap-300 ---")
    log(pd.read_csv("results/v10_cleaning_audit.csv", index_col=0).to_string())

if os.path.exists("results/v10_dropped_samples.csv"):
    log("\n--- Sample 5 Mislabeled Resumes Dropped by cleanlab ---")
    for i, row in pd.read_csv("results/v10_dropped_samples.csv").head(5).iterrows():
        log(f"#{i+1} | Dataset Label: {row['True_Label_In_Dataset']} | Predicted: {row['Model_Predicted']} ({row['Pred_Confidence']})")
        log(f"    Snippet: {str(row['Text_Snippet'])[:160]}...")

log("\n[2] HTML ARTIFACTS & DUPLICATE HYGIENE AUDIT")
log("-" * 60)
lspan_pat = re.compile(r"l[a-z]{2,25}span", re.IGNORECASE)
for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    hits = df["cleaned_resume"].astype(str).apply(lambda s: bool(lspan_pat.search(s))).sum()
    log(f"{name:5s}: l...span={hits:,} ({hits/len(df)*100:.2f}%) | exact_dups={df.duplicated(subset=['cleaned_resume']).sum():,}")

log("\n[3] DESCRIPTIVE STATISTICS OF NUMERIC FEATURES (REGRESSION/RANKING ONLY)")
log("-" * 60)
all_meta = pd.concat([train_meta, val_meta, test_meta], ignore_index=True)
num_cols = ["resume_length", "tech_skill_density", "years_experience", "job_desc_similarity"]
log(f"{'Feature':22s} {'Min':>9s} {'Mean':>9s} {'Median':>9s} {'Std':>9s} {'Max':>10s} {'Zeros':>16s}")
for col in num_cols:
    s = all_meta[col]
    zeros = int((s == 0).sum())
    log(f"{col:22s} {s.min():9.4f} {s.mean():9.4f} {s.median():9.4f} {s.std():9.4f} {s.max():10.4f} {zeros:>7,} ({zeros/len(s)*100:4.1f}%)")

log("\n[4] ALL CLASSIFIERS COMPARISON (VALIDATION SET)")
log("-" * 60)
if os.path.exists("results/classification_validation_comparison.csv"):
    log(pd.read_csv("results/classification_validation_comparison.csv").to_string(index=False))

log("\n[5] OVERFITTING & GENERALIZATION AUDIT (BEST CLASSIFIER)")
log("-" * 60)
log(f"Best Model: {model_info['best_model_name']} [{best_feat}]")
has_proba = hasattr(best_clf, "predict_proba")
for name, sp, y_s in [("Train", "train", y_train), ("Validation", "val", y_val), ("Test", "test", y_test)]:
    X_s = load_split_matrix(sp, best_feat)
    y_pred = best_clf.predict(X_s)
    if has_proba:
        proba = best_clf.predict_proba(X_s)
        log(
            f"{name:10s} ({len(y_s):,}) -> Top-1: {accuracy_score(y_s, y_pred):.4f} | "
            f"BalAcc: {balanced_accuracy_score(y_s, y_pred):.4f} | "
            f"Top-3: {top_k_accuracy_score(y_s, proba, k=3):.4f} | "
            f"Top-5: {top_k_accuracy_score(y_s, proba, k=5):.4f} | "
            f"Macro F1: {f1_score(y_s, y_pred, average='macro', zero_division=0):.4f} | "
            f"Weighted F1: {f1_score(y_s, y_pred, average='weighted', zero_division=0):.4f}"
        )

log(f"\n[6] FULL TEST CLASSIFICATION REPORT ({n_classes} CLASSES)")
log("-" * 60)
X_te = load_split_matrix("test", best_feat)
y_test_pred = best_clf.predict(X_te)
log(classification_report(y_test, y_test_pred, target_names=le.classes_, digits=4, zero_division=0))

log("\n[7] REGRESSION COEFFICIENTS, RESULTS & SVD EXPLAINED VARIANCE")
log("-" * 60)
if os.path.exists("results/regression_results.csv"):
    log(pd.read_csv("results/regression_results.csv").to_string(index=False))
    log("")

train_sim_max = float(train_meta["job_desc_similarity"].max()) + 1e-8
y_tr_score = np.clip(
    (0.50 * np.clip(train_meta["job_desc_similarity"] / train_sim_max, 0, 1)
     + 0.30 * np.clip(train_meta["tech_skill_density"] / 0.25, 0, 1)
     + 0.20 * np.clip(train_meta["years_experience"] / 15.0, 0, 1)) * 100.0,
    0, 100,
)
lr = LinearRegression().fit(scaler.transform(train_meta[num_cols]), y_tr_score)
for col, coef in zip(num_cols, lr.coef_):
    log(f"Coef [{col:20s}]: {coef:+.4f}")
log(f"Intercept                    : {lr.intercept_:.4f}")

svd = TruncatedSVD(n_components=min(100, X_train_tfidf.shape[1] - 1), random_state=42).fit(X_train_tfidf)
log(f"SVD (n={svd.n_components}) Explained Variance Ratio Sum: {svd.explained_variance_ratio_.sum():.4f} ({svd.explained_variance_ratio_.sum()*100:.2f}%)")

if os.path.exists("features/X_train_emb.npy"):
    log(f"\n[8] K-MEANS ON DENSE EMBEDDINGS (k={n_classes})")
    log("-" * 60)
    km_emb = KMeans(n_clusters=n_classes, n_init=10, random_state=42).fit_predict(np.load("features/X_train_emb.npy"))
    log(f"KMeans Embeddings (k={n_classes}) -> ARI: {adjusted_rand_score(train_meta['category'].values, km_emb):.4f} | NMI: {normalized_mutual_info_score(train_meta['category'].values, km_emb):.4f}")

log("\n[9] INFORMATION RETRIEVAL METRICS (TOP-5: BASELINE vs HYBRID v10)")
log("-" * 60)


def compute_ir(retrieved_cats, target_cat, total_rel, k=5):
    rel = (retrieved_cats == target_cat).astype(float)
    p = float(np.sum(rel) / k)
    r = float(np.sum(rel) / total_rel) if total_rel > 0 else 0.0
    mrr = next((1.0 / i for i, v in enumerate(rel, 1) if v == 1.0), 0.0)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel * disc))
    idcg = float(np.sum(disc[:min(int(total_rel), k)])) if total_rel > 0 else 0.0
    return p, r, mrr, (dcg / idcg if idcg > 0 else 0.0)


proba_test = best_clf.predict_proba(X_te) if has_proba else None
unique_jobs = test_df[["category", "instruction"]].drop_duplicates(subset=["category"]).reset_index(drop=True)
base_m, hyb_m = [], []
for _, row in unique_jobs.iterrows():
    tc = row["category"]
    sim_scores = cosine_similarity(category_centroids[tc], X_test_tfidf).flatten()
    total_rel = int(np.sum(test_meta["category"].values == tc))

    b_scores = 0.85 * sim_scores + 0.15 * test_meta["tech_skill_density"].values
    base_m.append(compute_ir(test_meta["category"].iloc[np.argsort(b_scores)[::-1][:5]].values, tc, total_rel))

    clf_match = proba_test[:, int(np.where(le.classes_ == tc)[0][0])] if has_proba else (y_test_pred == int(np.where(le.classes_ == tc)[0][0])).astype(float)
    reg_df = test_meta[num_cols].copy()
    reg_df["job_desc_similarity"] = sim_scores
    h_scores = 0.40 * clf_match + 0.60 * (np.clip(ridge_model.predict(scaler.transform(reg_df)), 0, 100) / 100.0)
    hyb_m.append(compute_ir(test_meta["category"].iloc[np.argsort(h_scores)[::-1][:5]].values, tc, total_rel))

bm, hm = np.mean(base_m, axis=0), np.mean(hyb_m, axis=0)
log(f"Baseline  -> P@5: {bm[0]:.4f} | R@5: {bm[1]:.4f} | MRR@5: {bm[2]:.4f} | NDCG@5: {bm[3]:.4f}")
log(f"Hybrid v10 -> P@5: {hm[0]:.4f} | R@5: {hm[1]:.4f} | MRR@5: {hm[2]:.4f} | NDCG@5: {hm[3]:.4f}")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\n[DONE] Saved full audit report to: {OUTPUT_FILE}")

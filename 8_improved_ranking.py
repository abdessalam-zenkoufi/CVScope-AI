import json
import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, load_npz
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("results", exist_ok=True)

print("1. Loading trained v10 classifier, calibration, features, and test data...", flush=True)
with open("models/best_model_info.json", "r", encoding="utf-8") as f:
    model_info = json.load(f)

with open("models/regression_calibration.json", "r", encoding="utf-8") as f:
    cal = json.load(f)

w_kw = float(cal["similarity_weights"]["kw_coverage"])
w_emb = float(cal["similarity_weights"]["emb_cosine"])
w_tfidf = float(cal["similarity_weights"]["tfidf_cosine"])

best_feature_name = model_info["best_feature_name"]
best_model_name = model_info["best_model_name"]
print(f"Loaded best model: {best_model_name} | Feature Set: [{best_feature_name}]", flush=True)
print(f"Loaded similarity weights: KW={w_kw:.2f} | Emb={w_emb:.2f} | TF-IDF={w_tfidf:.2f}", flush=True)

best_clf = joblib.load("models/best_classifier.joblib")
le = joblib.load("models/label_encoder.joblib")
tfidf_vectorizer = joblib.load("features/tfidf_vectorizer.joblib")
reg_scaler = joblib.load("models/reg_scaler.joblib")
ridge_model = joblib.load("models/ridge_regressor.joblib")
category_centroids = joblib.load("features/category_centroids.joblib")
emb_category_centroids = joblib.load("features/emb_category_centroids.joblib")
category_keywords = joblib.load("features/category_keywords.joblib")

X_test_tfidf = load_npz("features/X_test_tfidf.npz")
X_test_emb = np.load("features/X_test_emb.npy").astype(np.float32)
test_meta = pd.read_parquet("features/meta_test.parquet")
test_df = pd.read_parquet("test.parquet")

if best_feature_name == "BoW":
    X_test_clf = load_npz("features/X_test_bow.npz").astype(np.float32)
elif best_feature_name == "TF-IDF":
    X_test_clf = X_test_tfidf
elif best_feature_name == "Dense Embeddings (MiniLM-Chunked)":
    X_test_clf = X_test_emb
elif best_feature_name == "TF-IDF + Dense Embeddings":
    X_test_clf = hstack([X_test_tfidf, csr_matrix(X_test_emb)]).tocsr()
else:
    raise ValueError(f"Unknown feature set: {best_feature_name}")

has_proba = hasattr(best_clf, "predict_proba")
proba_matrix = best_clf.predict_proba(X_test_clf) if has_proba else None
pred_cats = None if has_proba else le.inverse_transform(best_clf.predict(X_test_clf))

unique_jobs = test_df[["category", "instruction"]].drop_duplicates(subset=["category"]).reset_index(drop=True)
test_token_sets = [set(str(t).split()) for t in test_df["cleaned_resume"].tolist()]

K, W_CLF, W_RIDGE = 5, 0.40, 0.60
num_cols = ["resume_length", "tech_skill_density", "years_experience", "hybrid_similarity"]


def compute_hybrid_sim_for_category(tc):
    tfidf_sims = cosine_similarity(category_centroids[tc], X_test_tfidf).flatten()
    emb_sims = cosine_similarity(emb_category_centroids[tc], X_test_emb).flatten()
    jd_set = set(category_keywords[tc])
    kw_covs = np.array([len(jd_set.intersection(rs)) / len(jd_set) if jd_set else 0.0 for rs in test_token_sets], dtype=np.float32)
    return (w_kw * kw_covs) + (w_emb * emb_sims) + (w_tfidf * tfidf_sims)


def compute_ir_metrics(retrieved_cats, target_cat, total_rel, k=5):
    rel = (retrieved_cats == target_cat).astype(float)
    p = float(np.sum(rel) / k)
    r = float(np.sum(rel) / total_rel) if total_rel > 0 else 0.0
    mrr = next((1.0 / i for i, v in enumerate(rel, 1) if v == 1.0), 0.0)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel * disc))
    idcg = float(np.sum(disc[:min(int(total_rel), k)])) if total_rel > 0 else 0.0
    return p, r, mrr, (dcg / idcg if idcg > 0 else 0.0)


precisions, recalls, mrrs, ndcgs = [], [], [], []
for _, row in unique_jobs.iterrows():
    tc = row["category"]
    hyb_sim = compute_hybrid_sim_for_category(tc)
    clf_match = proba_matrix[:, int(np.where(le.classes_ == tc)[0][0])] if has_proba else (pred_cats == tc).astype(float)

    reg_df = test_meta[["resume_length", "tech_skill_density", "years_experience"]].copy()
    reg_df["hybrid_similarity"] = hyb_sim
    ridge_norm = np.clip(ridge_model.predict(reg_scaler.transform(reg_df[num_cols])), 0, 100) / 100.0

    hybrid_scores = (W_CLF * clf_match) + (W_RIDGE * ridge_norm)
    top_k = np.argsort(hybrid_scores)[::-1][:K]
    p5, r5, mrr5, ndcg5 = compute_ir_metrics(
        test_meta["category"].iloc[top_k].values, tc, int(np.sum(test_meta["category"].values == tc)), K
    )
    precisions.append(p5)
    recalls.append(r5)
    mrrs.append(mrr5)
    ndcgs.append(ndcg5)

mean_p5, mean_r5, mean_mrr5, mean_ndcg5 = map(lambda x: float(np.mean(x)), (precisions, recalls, mrrs, ndcgs))
print(f"\nEvaluated Hybrid v10 ({W_CLF:.2f} {best_model_name} + {W_RIDGE:.2f} Ridge) across {len(unique_jobs)} categories:", flush=True)
print(f"Hybrid Mean Precision@5 : {mean_p5:.4f}", flush=True)
print(f"Hybrid Mean Recall@5    : {mean_r5:.4f}", flush=True)
print(f"Hybrid Mean MRR@5       : {mean_mrr5:.4f}", flush=True)
print(f"Hybrid Mean NDCG@5      : {mean_ndcg5:.4f}", flush=True)

pd.DataFrame([{
    "Model": f"Hybrid v10 ({W_CLF:.2f} Clf + {W_RIDGE:.2f} Ridge)",
    "Classifier": best_model_name,
    "Feature_Set": best_feature_name,
    "Precision@5": round(mean_p5, 4),
    "Recall@5": round(mean_r5, 4),
    "MRR@5": round(mean_mrr5, 4),
    "NDCG@5": round(mean_ndcg5, 4),
}]).to_csv("results/hybrid_ranking_summary.csv", index=False)

demo_cat = "Sales & Business Development" if "Sales & Business Development" in unique_jobs["category"].values else unique_jobs["category"].iloc[0]
hyb_sim = compute_hybrid_sim_for_category(demo_cat)
clf_match = proba_matrix[:, int(np.where(le.classes_ == demo_cat)[0][0])] if has_proba else (pred_cats == demo_cat).astype(float)
reg_df = test_meta[["resume_length", "tech_skill_density", "years_experience"]].copy()
reg_df["hybrid_similarity"] = hyb_sim
demo_scores = (W_CLF * clf_match) + (W_RIDGE * (np.clip(ridge_model.predict(reg_scaler.transform(reg_df[num_cols])), 0, 100) / 100.0))

print(f"\n--- Hybrid v10 Top-5 Candidates for '{demo_cat}' ---", flush=True)
for rank, idx in enumerate(np.argsort(demo_scores)[::-1][:5], start=1):
    print(
        f"Rank #{rank}: True Category = {test_meta['category'].iloc[idx]:30s} | "
        f"Hybrid Score = {demo_scores[idx]:.3f} | Words = {test_meta['resume_length'].iloc[idx]} | "
        f"Skill Density = {test_meta['tech_skill_density'].iloc[idx]:.3f}",
        flush=True,
    )

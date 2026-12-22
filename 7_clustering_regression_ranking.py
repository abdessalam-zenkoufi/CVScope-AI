import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    mean_absolute_error,
    normalized_mutual_info_score,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize
import umap

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

RANDOM_STATE = 42

# أوزان التشابه الموحّدة (تُحفَظ في JSON وتُقرأ منه في المرحلتين 8 والواجهة)
W_KW_SIM = 0.70
W_EMB_SIM = 0.20
W_TFIDF_SIM = 0.10
TOP_N_KEYWORDS = 30

print("1. Loading feature matrices, embeddings, texts, and metadata...", flush=True)
X_train_tfidf = load_npz("features/X_train_tfidf.npz")
X_test_tfidf = load_npz("features/X_test_tfidf.npz")

X_train_emb = np.load("features/X_train_emb.npy").astype(np.float32)
X_test_emb = np.load("features/X_test_emb.npy").astype(np.float32)
X_train_emb_norm = normalize(X_train_emb, norm="l2")

train_df = pd.read_parquet("train.parquet")
test_df = pd.read_parquet("test.parquet")
train_meta = pd.read_parquet("features/meta_train.parquet").copy()
test_meta = pd.read_parquet("features/meta_test.parquet").copy()

tfidf_vectorizer = joblib.load("features/tfidf_vectorizer.joblib")
category_centroids = joblib.load("features/category_centroids.joblib")

y_true = train_meta["category"].values
n_classes = int(train_meta["category"].nunique())
n_train = len(train_meta)
n_test = len(test_meta)

# ==============================================================================
# الجزء الأول: التجميع غير الخاضع للإشراف (SVD vs Embeddings vs UMAP 15D)
# ==============================================================================
print("\n==================== PART 1: CLUSTERING ====================", flush=True)
n_components = min(100, X_train_tfidf.shape[1] - 1, max(2, n_train - 1))
print(f"Reducing TF-IDF dimensions to {n_components} using TruncatedSVD...", flush=True)
svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
X_train_svd = svd.fit_transform(X_train_tfidf)
print(
    f"SVD (n={n_components}) Explained Variance Ratio Sum: "
    f"{svd.explained_variance_ratio_.sum():.4f} ({svd.explained_variance_ratio_.sum() * 100:.2f}%)",
    flush=True,
)

print("Building UMAP (15D for clustering, 2D for visualization — unsupervised)...", flush=True)
umap_cluster = umap.UMAP(
    n_components=15,
    n_neighbors=15,
    min_dist=0.0,
    metric="cosine",
    random_state=RANDOM_STATE,
)
X_train_umap15 = umap_cluster.fit_transform(X_train_emb_norm)

umap_2d = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=RANDOM_STATE,
)
X_train_umap2d = umap_2d.fit_transform(X_train_emb_norm)

spaces = [
    ("TF-IDF + SVD (100)", X_train_svd),
    ("MiniLM Emb (384, L2)", X_train_emb_norm),
    ("MiniLM Emb + UMAP (15)", X_train_umap15),
]

cluster_results = []
best_ari = -1.0
best_cluster_info = None

# لتغذية ملخص clustering_and_ranking_summary.csv بالنتائج الدقيقة
km_umap_metrics = None
cah_umap_metrics = None
km_svd_metrics = None


def evaluate_clustering(space_name, algo_name, X_space, labels):
    global best_ari, best_cluster_info, km_umap_metrics, cah_umap_metrics, km_svd_metrics
    sil = silhouette_score(X_space, labels)
    db = davies_bouldin_score(X_space, labels)
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)
    print(
        f"{space_name:24s} | {algo_name:12s} -> Sil: {sil:.4f} | DB: {db:.4f} | "
        f"ARI: {ari:.4f} | NMI: {nmi:.4f}",
        flush=True,
    )
    cluster_results.append({
        "Space": space_name,
        "Algorithm": algo_name,
        "Silhouette": round(sil, 4),
        "Davies_Bouldin": round(db, 4),
        "ARI": round(ari, 4),
        "NMI": round(nmi, 4),
    })
    if space_name == "TF-IDF + SVD (100)" and algo_name == "K-Means":
        km_svd_metrics = (sil, db, ari, nmi)
    if space_name == "MiniLM Emb + UMAP (15)" and algo_name == "K-Means":
        km_umap_metrics = (sil, db, ari, nmi)
    if space_name == "MiniLM Emb + UMAP (15)" and algo_name == "CAH (Ward)":
        cah_umap_metrics = (sil, db, ari, nmi)
    if ari > best_ari:
        best_ari = ari
        best_cluster_info = (space_name, algo_name, labels)


for s_name, X_s in spaces:
    km_labels = KMeans(n_clusters=n_classes, n_init=20, random_state=RANDOM_STATE).fit_predict(X_s)
    evaluate_clustering(s_name, "K-Means", X_s, km_labels)

    cah_labels = AgglomerativeClustering(n_clusters=n_classes, linkage="ward").fit_predict(X_s)
    evaluate_clustering(s_name, "CAH (Ward)", X_s, cah_labels)

    if X_s.shape[1] <= 100:
        gmm_labels = GaussianMixture(n_components=n_classes, n_init=5, random_state=RANDOM_STATE).fit_predict(X_s)
        evaluate_clustering(s_name, "GMM", X_s, gmm_labels)

pd.DataFrame(cluster_results).sort_values(by="ARI", ascending=False).to_csv(
    "results/v10_clustering_experiments.csv", index=False
)

print(
    f"\nBEST CLUSTERING: {best_cluster_info[1]} on [{best_cluster_info[0]}] (ARI = {best_ari:.4f})",
    flush=True,
)

# فحص أفضل عدد مجموعات (k = 5..16) عبر Elbow & Silhouette على UMAP (15D)
print("Running Elbow & Silhouette sweep (k=5..16) on MiniLM Emb + UMAP (15)...", flush=True)
ks = list(range(5, 17))
inertias, sils = [], []
for k in ks:
    km_k = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    lbls_k = km_k.fit_predict(X_train_umap15)
    inertias.append(km_k.inertia_)
    sils.append(silhouette_score(X_train_umap15, lbls_k))

best_k_sil = ks[int(np.argmax(sils))]
print(f"Peak Silhouette k = {best_k_sil} (Silhouette = {max(sils):.4f}) | True k = {n_classes}", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(ks, inertias, marker="o", color="#1e3a8a")
axes[0].axvline(n_classes, color="#dc2626", linestyle="--", label=f"k={n_classes} (true)")
axes[0].set_title("Elbow Method (UMAP 15D)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].legend()

axes[1].plot(ks, sils, marker="o", color="#15803d")
axes[1].axvline(n_classes, color="#dc2626", linestyle="--", label=f"k={n_classes} (true)")
axes[1].set_title("Silhouette Score vs k (UMAP 15D)")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/v10_clustering_elbow_silhouette.png", dpi=180)
plt.close()

# أهم 8 كلمات مفتاحية لكل Cluster في أفضل نموذج تجميع
print(f"\nTop-8 TF-IDF Keywords per Cluster ({best_cluster_info[1]} on {best_cluster_info[0]}):", flush=True)
feature_names = tfidf_vectorizer.get_feature_names_out()
best_labels = best_cluster_info[2]
for cid in range(n_classes):
    mask = best_labels == cid
    mean_vec = np.asarray(X_train_tfidf[mask].mean(axis=0)).flatten()
    top_words = [feature_names[i] for i in np.argsort(mean_vec)[::-1][:8]]
    dom_counts = pd.Series(y_true[mask]).value_counts()
    dom_cat = dom_counts.index[0]
    dom_pct = (dom_counts.iloc[0] / mask.sum()) * 100
    print(f"Cluster {cid:2d} (n={mask.sum():3d}) | Dominant: {dom_cat:30s} ({dom_pct:4.1f}%) | {', '.join(top_words)}")

# رسم UMAP 2D: الفئات الحقيقية مقابل المجموعات المكتشفة
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
cats = sorted(pd.unique(y_true))
cat_to_id = {c: i for i, c in enumerate(cats)}
y_ids = np.array([cat_to_id[c] for c in y_true])

sc1 = axes[0].scatter(X_train_umap2d[:, 0], X_train_umap2d[:, 1], c=y_ids, cmap="tab20", s=12, alpha=0.8)
axes[0].set_title(f"True Job Families ({n_classes} Classes) — UMAP 2D")
handles, _ = sc1.legend_elements()
axes[0].legend(handles, cats, fontsize=7, loc="best", frameon=True)

axes[1].scatter(X_train_umap2d[:, 0], X_train_umap2d[:, 1], c=best_labels, cmap="tab20", s=12, alpha=0.8)
axes[1].set_title(f"Discovered Clusters: {best_cluster_info[1]} on {best_cluster_info[0]} (ARI={best_ari:.3f})")

plt.tight_layout()
plt.savefig("results/v10_clustering_umap2d.png", dpi=180)
plt.close()

# ==============================================================================
# الجزء الثاني: استخراج الكلمات المرجعية ومراكز التضمين من Train فقط
# ==============================================================================
print("\n==================== PART 2: REGRESSION (KW + EMB + TF-IDF) ====================", flush=True)
train_cats = train_meta["category"].values

# 1. مراكز التضمين الدلالي (Train-only)
emb_category_centroids = {}
for cat in sorted(train_meta["category"].unique()):
    mask = train_cats == cat
    mean_vec = X_train_emb[mask].mean(axis=0)
    norm = np.linalg.norm(mean_vec)
    emb_category_centroids[cat] = (mean_vec / norm if norm > 0 else mean_vec).astype(np.float32).reshape(1, -1)
joblib.dump(emb_category_centroids, "features/emb_category_centroids.joblib")

# 2. أهم 30 كلمة مفتاحية أحادية لكل تخصص (Train-only) كوصف وظيفي مرجعي
unigram_mask = np.array([" " not in term and len(term) > 1 for term in feature_names])
category_keywords = {}
for cat in sorted(train_meta["category"].unique()):
    mask = train_cats == cat
    mean_tfidf = np.asarray(X_train_tfidf[mask].mean(axis=0)).flatten()
    mean_tfidf_uni = np.where(unigram_mask, mean_tfidf, -1.0)
    top_idx = np.argsort(mean_tfidf_uni)[::-1][:TOP_N_KEYWORDS]
    category_keywords[cat] = [str(feature_names[i]) for i in top_idx if mean_tfidf_uni[i] > 0]
joblib.dump(category_keywords, "features/category_keywords.joblib")
print(
    f"Saved {len(emb_category_centroids)} Embedding centroids & "
    f"top-{TOP_N_KEYWORDS} Train-only keywords per class -> features/",
    flush=True,
)


def compute_emb_centroid_sim(X_emb_mat, categories):
    sims = np.zeros(X_emb_mat.shape[0], dtype=np.float32)
    for i, cat in enumerate(categories):
        centroid = emb_category_centroids.get(cat)
        if centroid is not None:
            sims[i] = float(cosine_similarity(X_emb_mat[i : i + 1], centroid)[0][0])
    return np.nan_to_num(sims, nan=0.0)


def compute_kw_coverage(texts, categories):
    covs = np.zeros(len(texts), dtype=np.float32)
    kw_sets = {c: set(words) for c, words in category_keywords.items()}
    for i, (t, cat) in enumerate(zip(texts, categories)):
        jd_set = kw_sets.get(cat)
        if not jd_set:
            continue
        res_set = set(str(t).split())
        covs[i] = len(jd_set.intersection(res_set)) / len(jd_set)
    return covs


train_meta["emb_similarity"] = compute_emb_centroid_sim(X_train_emb, train_meta["category"].values)
test_meta["emb_similarity"] = compute_emb_centroid_sim(X_test_emb, test_meta["category"].values)

train_meta["kw_coverage"] = compute_kw_coverage(train_df["cleaned_resume"].tolist(), train_meta["category"].values)
test_meta["kw_coverage"] = compute_kw_coverage(test_df["cleaned_resume"].tolist(), test_meta["category"].values)

train_meta["hybrid_similarity"] = (
    W_KW_SIM * train_meta["kw_coverage"]
    + W_EMB_SIM * train_meta["emb_similarity"]
    + W_TFIDF_SIM * train_meta["job_desc_similarity"]
)
test_meta["hybrid_similarity"] = (
    W_KW_SIM * test_meta["kw_coverage"]
    + W_EMB_SIM * test_meta["emb_similarity"]
    + W_TFIDF_SIM * test_meta["job_desc_similarity"]
)

num_cols = ["resume_length", "tech_skill_density", "years_experience", "hybrid_similarity"]

# Scaler مخصص للانحدار فقط (لا يلمس features/scaler.joblib)
reg_scaler = StandardScaler()
X_train_reg = reg_scaler.fit_transform(train_meta[num_cols])
X_test_reg = reg_scaler.transform(test_meta[num_cols])
joblib.dump(reg_scaler, "models/reg_scaler.joblib")

# حدود المعايرة الواقعية (P05 / P95) من بيانات التدريب فقط
sim_p05 = float(np.percentile(train_meta["hybrid_similarity"], 5))
sim_p95 = float(np.percentile(train_meta["hybrid_similarity"], 95))
skill_p05 = float(np.percentile(train_meta["tech_skill_density"], 5))
skill_p95 = float(np.percentile(train_meta["tech_skill_density"], 95))
exp_cap = 10.0

calibration_info = {
    "similarity_weights": {
        "kw_coverage": W_KW_SIM,
        "emb_cosine": W_EMB_SIM,
        "tfidf_cosine": W_TFIDF_SIM,
    },
    "top_n_keywords": TOP_N_KEYWORDS,
    "sim_p05": round(sim_p05, 4),
    "sim_p95": round(sim_p95, 4),
    "skill_p05": round(skill_p05, 4),
    "skill_p95": round(skill_p95, 4),
    "exp_cap": exp_cap,
    "exp_scaling": f"log1p(min(exp, {exp_cap})) / log1p({exp_cap})",
    "target_weights": {"hybrid_similarity": 0.55, "skill_density": 0.25, "experience": 0.20},
}
with open("models/regression_calibration.json", "w", encoding="utf-8") as f:
    json.dump(calibration_info, f, indent=2, ensure_ascii=False)

print(
    f"Train Calibration -> KW_Cov mean={train_meta['kw_coverage'].mean():.4f} | "
    f"HybridSim [P05={sim_p05:.4f}, P95={sim_p95:.4f}] | "
    f"Skill [P05={skill_p05:.4f}, P95={skill_p95:.4f}] | Exp log-cap={exp_cap} yrs",
    flush=True,
)


def compute_compatibility_target(df_meta):
    sim_norm = np.clip((df_meta["hybrid_similarity"] - sim_p05) / (sim_p95 - sim_p05 + 1e-8), 0, 1)
    skill_norm = np.clip((df_meta["tech_skill_density"] - skill_p05) / (skill_p95 - skill_p05 + 1e-8), 0, 1)
    exp_norm = np.log1p(np.clip(df_meta["years_experience"], 0, exp_cap)) / np.log1p(exp_cap)
    score = (0.55 * sim_norm + 0.25 * skill_norm + 0.20 * exp_norm) * 100.0
    return np.clip(score, 0, 100)


y_train_score = compute_compatibility_target(train_meta)
y_test_score = compute_compatibility_target(test_meta)

regressors = {
    "Multiple Linear Regression": LinearRegression(),
    "Ridge Regression (alpha=1.0)": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Lasso Regression (alpha=0.1)": Lasso(alpha=0.1, random_state=RANDOM_STATE),
}

reg_results = []
for name, reg in regressors.items():
    reg.fit(X_train_reg, y_train_score)
    if "Ridge" in name:
        joblib.dump(reg, "models/ridge_regressor.joblib")
    preds = np.clip(reg.predict(X_test_reg), 0, 100)

    mae = mean_absolute_error(y_test_score, preds)
    rmse = root_mean_squared_error(y_test_score, preds)
    r2 = r2_score(y_test_score, preds)

    print(f"{name:28s} -> MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}", flush=True)
    reg_results.append({
        "Model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    })

pd.DataFrame(reg_results).to_csv("results/regression_results.csv", index=False)

# ==============================================================================
# الجزء الثالث: ترتيب واسترجاع أفضل 5 مرشحين (Baseline Top-5 Ranking)
# ==============================================================================
print("\n==================== PART 3: BASELINE TOP-5 RANKING ====================", flush=True)
unique_jobs = test_df[["category", "instruction"]].drop_duplicates(subset=["category"]).reset_index(drop=True)

K = 5
precisions_at_k, recalls_at_k, mrrs_at_k, ndcgs_at_k = [], [], [], []


def compute_ir_metrics(retrieved_cats, target_cat, total_rel, k=5):
    rel = (retrieved_cats == target_cat).astype(float)
    p_at_k = float(np.sum(rel) / k)
    r_at_k = float(np.sum(rel) / total_rel) if total_rel > 0 else 0.0
    mrr = 0.0
    for i, val in enumerate(rel, start=1):
        if val == 1.0:
            mrr = 1.0 / i
            break
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel * discounts))
    ideal_hits = min(int(total_rel), k)
    idcg = float(np.sum(discounts[:ideal_hits])) if ideal_hits > 0 else 0.0
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return p_at_k, r_at_k, mrr, ndcg


for _, row in unique_jobs.iterrows():
    target_cat = row["category"]
    if target_cat in category_centroids:
        sim_scores = cosine_similarity(category_centroids[target_cat], X_test_tfidf).flatten()
    else:
        jd_vec = tfidf_vectorizer.transform([str(row["instruction"]).lower()])
        sim_scores = cosine_similarity(jd_vec, X_test_tfidf).flatten()

    baseline_scores = 0.85 * sim_scores + 0.15 * test_meta["tech_skill_density"].values
    top_k_indices = np.argsort(baseline_scores)[::-1][:K]
    retrieved_categories = test_meta["category"].iloc[top_k_indices].values
    total_relevant = int(np.sum(test_meta["category"].values == target_cat))

    p5, r5, mrr5, ndcg5 = compute_ir_metrics(retrieved_categories, target_cat, total_relevant, K)
    precisions_at_k.append(p5)
    recalls_at_k.append(r5)
    mrrs_at_k.append(mrr5)
    ndcgs_at_k.append(ndcg5)

mean_p5 = float(np.mean(precisions_at_k))
mean_r5 = float(np.mean(recalls_at_k))
mean_mrr5 = float(np.mean(mrrs_at_k))
mean_ndcg5 = float(np.mean(ndcgs_at_k))

print(f"Evaluated across {len(unique_jobs)} unique job categories on Test Set ({n_test:,} candidates):", flush=True)
print(f"Baseline Mean Precision@5 : {mean_p5:.4f}", flush=True)
print(f"Baseline Mean Recall@5    : {mean_r5:.4f}", flush=True)
print(f"Baseline Mean MRR@5       : {mean_mrr5:.4f}", flush=True)
print(f"Baseline Mean NDCG@5      : {mean_ndcg5:.4f}", flush=True)

summary_df = pd.DataFrame([
    {
        "Task": f"Clustering - KMeans SVD (k={n_classes})",
        "Metric_1": f"Silhouette={km_svd_metrics[0]:.4f}",
        "Metric_2": f"Davies-Bouldin={km_svd_metrics[1]:.4f}",
        "Metric_3": f"ARI={km_svd_metrics[2]:.4f} | NMI={km_svd_metrics[3]:.4f}",
    },
    {
        "Task": f"Clustering - KMeans UMAP15 (k={n_classes})",
        "Metric_1": f"Silhouette={km_umap_metrics[0]:.4f}",
        "Metric_2": f"Davies-Bouldin={km_umap_metrics[1]:.4f}",
        "Metric_3": f"ARI={km_umap_metrics[2]:.4f} | NMI={km_umap_metrics[3]:.4f}",
    },
    {
        "Task": f"Clustering - CAH UMAP15 (k={n_classes})",
        "Metric_1": f"Silhouette={cah_umap_metrics[0]:.4f}",
        "Metric_2": f"Davies-Bouldin={cah_umap_metrics[1]:.4f}",
        "Metric_3": f"ARI={cah_umap_metrics[2]:.4f} | NMI={cah_umap_metrics[3]:.4f}",
    },
    {
        "Task": "Ranking - Baseline Top-5",
        "Metric_1": f"Precision@5={mean_p5:.4f}",
        "Metric_2": f"Recall@5={mean_r5:.4f}",
        "Metric_3": f"MRR@5={mean_mrr5:.4f} | NDCG@5={mean_ndcg5:.4f}",
    },
])
summary_df.to_csv("results/clustering_and_ranking_summary.csv", index=False)
print("\nAll v10 unified UMAP clustering + KW+Emb+TFIDF regression results saved in 'models/' and 'results/'!", flush=True)

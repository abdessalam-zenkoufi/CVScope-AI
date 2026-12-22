import os
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, save_npz
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from utils import compute_skill_density, extract_years_experience

os.makedirs("features", exist_ok=True)

print("1. Loading train, validation, and test datasets...")
train_df = pd.read_parquet("train.parquet")
val_df = pd.read_parquet("val.parquet")
test_df = pd.read_parquet("test.parquet")

# 2. استخراج الميزات الرقمية (تُستخدم فقط في الانحدار والترتيب، وليس في التصنيف)
print("2. Extracting domain-specific numeric features (for Regression/Ranking only)...")
for df in (train_df, val_df, test_df):
    df["resume_length"] = df["cleaned_resume"].apply(lambda x: len(str(x).split()))
    df["tech_skill_density"] = df["cleaned_resume"].apply(compute_skill_density)
    df["years_experience"] = df["Resume_test"].apply(extract_years_experience)

# 3. استخراج Bag of Words (مدرّب حصرياً على بيانات التدريب)
print("3. Fitting Bag of Words (CountVectorizer) strictly on Train...")
bow_vectorizer = CountVectorizer(max_features=10000, min_df=2)
X_train_bow = bow_vectorizer.fit_transform(train_df["cleaned_resume"])
X_val_bow = bow_vectorizer.transform(val_df["cleaned_resume"])
X_test_bow = bow_vectorizer.transform(test_df["cleaned_resume"])

# 4. استخراج TF-IDF (1-2 grams) مدرّب حصرياً على بيانات التدريب
print("4. Fitting TF-IDF (1-2 grams) strictly on Train...")
tfidf_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=8000,
    min_df=2,
    sublinear_tf=True,
)
X_train_tfidf = tfidf_vectorizer.fit_transform(train_df["cleaned_resume"])
X_val_tfidf = tfidf_vectorizer.transform(val_df["cleaned_resume"])
X_test_tfidf = tfidf_vectorizer.transform(test_df["cleaned_resume"])

# 5. حساب التمثيل المرجعي (Centroids) لكل تخصص من بيانات التدريب (Train) فقط
print("5. Computing category centroids strictly from Train TF-IDF...")
category_centroids = {}
train_cats = train_df["category"].values
for cat in sorted(train_df["category"].unique()):
    mask = train_cats == cat
    centroid = np.asarray(X_train_tfidf[mask].mean(axis=0))
    category_centroids[cat] = csr_matrix(centroid)

joblib.dump(category_centroids, "features/category_centroids.joblib")

# حساب job_desc_similarity بنفس الطريقة التي ستستخدمها الواجهة تماماً
print("6. Computing job_desc_similarity using Train-only category centroids...")
def compute_centroid_similarity(X_mat, categories):
    sims = np.zeros(X_mat.shape[0], dtype=np.float32)
    for i, cat in enumerate(categories):
        centroid = category_centroids.get(cat)
        if centroid is not None:
            sims[i] = float(cosine_similarity(X_mat[i], centroid)[0][0])
    return np.nan_to_num(sims, nan=0.0)

train_df["job_desc_similarity"] = compute_centroid_similarity(X_train_tfidf, train_df["category"].values)
val_df["job_desc_similarity"] = compute_centroid_similarity(X_val_tfidf, val_df["category"].values)
test_df["job_desc_similarity"] = compute_centroid_similarity(X_test_tfidf, test_df["category"].values)

# 6. تدريب StandardScaler على الميزات الرقمية من Train فقط (للانحدار والترتيب)
print("7. Fitting StandardScaler on numeric features strictly from Train...")
num_cols = ["resume_length", "tech_skill_density", "years_experience", "job_desc_similarity"]
scaler = StandardScaler()
scaler.fit(train_df[num_cols])

# 7. حفظ المصفوفات والمحولات
print("8. Saving feature matrices, metadata, and fitted transformers...")
save_npz("features/X_train_bow.npz", X_train_bow)
save_npz("features/X_val_bow.npz", X_val_bow)
save_npz("features/X_test_bow.npz", X_test_bow)

save_npz("features/X_train_tfidf.npz", X_train_tfidf)
save_npz("features/X_val_tfidf.npz", X_val_tfidf)
save_npz("features/X_test_tfidf.npz", X_test_tfidf)

train_df[["category"] + num_cols].to_parquet("features/meta_train.parquet", index=False)
val_df[["category"] + num_cols].to_parquet("features/meta_val.parquet", index=False)
test_df[["category"] + num_cols].to_parquet("features/meta_test.parquet", index=False)

joblib.dump(bow_vectorizer, "features/bow_vectorizer.joblib")
joblib.dump(tfidf_vectorizer, "features/tfidf_vectorizer.joblib")
joblib.dump(scaler, "features/scaler.joblib")

print("\n--- Text Feature Summary ---")
print(f"BoW shape    -> Train: {X_train_bow.shape} | Val: {X_val_bow.shape} | Test: {X_test_bow.shape}")
print(f"TF-IDF shape -> Train: {X_train_tfidf.shape} | Val: {X_val_tfidf.shape} | Test: {X_test_tfidf.shape}")
print(f"Saved {len(category_centroids)} Train-only centroids -> features/category_centroids.joblib")

# 8. استخراج Dense Embeddings عبر Sentence-Transformers مع Chunking
print("\n9. Extracting Sentence-Transformer Embeddings with Chunking (CUDA if available)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
emb_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

def encode_with_chunking(texts, chunk_size=220, overlap=40, batch_size=64):
    all_embs = []
    for t in texts:
        words = str(t).split()
        if not words:
            all_embs.append(np.zeros(384, dtype=np.float32))
            continue
        chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size - overlap)]
        chunks = chunks[:6]
        c_embs = emb_model.encode(
            chunks,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        mean_emb = np.mean(c_embs, axis=0)
        norm = np.linalg.norm(mean_emb)
        all_embs.append(mean_emb / norm if norm > 0 else mean_emb)
    return np.vstack(all_embs).astype(np.float32)

np.save("features/X_train_emb.npy", encode_with_chunking(train_df["cleaned_resume"].tolist()))
np.save("features/X_val_emb.npy", encode_with_chunking(val_df["cleaned_resume"].tolist()))
np.save("features/X_test_emb.npy", encode_with_chunking(test_df["cleaned_resume"].tolist()))
print("Saved dense embeddings -> features/X_*_emb.npy")

print("\nSample Numeric Metadata (Train first 3 rows):")
print(train_df[["category"] + num_cols].head(3))

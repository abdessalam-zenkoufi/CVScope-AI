import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.preprocessing import LabelEncoder
from cleanlab.filter import find_label_issues

from utils import (
    CATEGORY_MAP,
    TECH_FAMILIES,
    anonymize_and_clean,
    compute_skill_density,
    extract_category,
    extract_years_experience,
)
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.preprocessing import StandardScaler

MIN_SAMPLES = 30
MAX_TOTAL_SAMPLES_PER_CLASS = 300  # سقف متوازن موحّد لجميع الفئات الـ 11
RANDOM_STATE = 42

os.makedirs("results", exist_ok=True)

print("1. Loading raw dataset...")
df = pd.read_parquet("resumes_raw.parquet")

# حذف العمود الفارغ والصفوف التي تحتوي على نصوص فارغة
df = df.drop(columns=["input"], errors="ignore")
df = df.dropna(subset=["instruction", "Resume_test"]).copy()

# استخراج الفئة الوظيفية وتطبيق الدمج الدلالي الجديد من utils.py
df["raw_category"] = df["instruction"].apply(extract_category)
df["category"] = df["raw_category"].replace(CATEGORY_MAP)

# حذف السير الذاتية المكررة لمنع تسرب البيانات
before_dedup = len(df)
df = df.drop_duplicates(subset=["Resume_test"]).reset_index(drop=True)
print(f"Removed {before_dedup - len(df)} duplicate resumes. Remaining: {len(df)}")

# تصفية الفئات النادرة جداً (< 30 عينة)
class_counts = df["category"].value_counts()
valid_classes = class_counts[class_counts >= MIN_SAMPLES].index
removed_classes = class_counts[class_counts < MIN_SAMPLES].index.tolist()
df = df[df["category"].isin(valid_classes)].reset_index(drop=True)
print(f"Filtered out {len(removed_classes)} rare classes (< {MIN_SAMPLES} samples): {removed_classes}")
print(f"Remaining valid classes: {df['category'].nunique()} | Remaining rows: {len(df)}")

print("2. Anonymizing and cleaning resumes (this may take 1-2 minutes)...")
df["cleaned_resume"] = df["Resume_test"].apply(anonymize_and_clean)

counts_before_clean = df["category"].value_counts().rename("Before_Cleaning")

# الطبقة 3: حذف التكرارات المتعارضة بعد التنظيف وحذف السير الأقل من 30 كلمة
clean_conflict_counts = df.groupby("cleaned_resume")["category"].nunique()
conflicting_texts = clean_conflict_counts[clean_conflict_counts > 1].index
before_conflict = len(df)
df = df[~df["cleaned_resume"].isin(conflicting_texts)].reset_index(drop=True)
df = df.drop_duplicates(subset=["cleaned_resume"], keep="first").reset_index(drop=True)
print(f"Layer 3a: Removed {before_conflict - len(df)} conflicting/duplicate cleaned resumes. Remaining: {len(df)}")

df["word_count"] = df["cleaned_resume"].str.split().str.len()
before_len = len(df)
df = df[df["word_count"] >= 30].reset_index(drop=True)
print(f"Layer 3b: Removed {before_len - len(df)} short resumes (< 30 words). Remaining: {len(df)}")

final_counts = df["category"].value_counts()
df = df[df["category"].isin(final_counts[final_counts >= MIN_SAMPLES].index)].reset_index(drop=True)

# الطبقة 4: استخراج ميزات عالية الدقة مؤقتاً لتغذية cleanlab (نفس منهجية v10)
print("Layer 4: Extracting TF-IDF (1-3 grams) + numeric features for cleanlab audit...")
df["_skill_d"] = df["cleaned_resume"].apply(compute_skill_density)
df["_exp"] = df["Resume_test"].apply(extract_years_experience)

tfidf_cl = TfidfVectorizer(ngram_range=(1, 3), max_features=20000, min_df=2, sublinear_tf=True)
X_res_cl = tfidf_cl.fit_transform(df["cleaned_resume"])
X_jd_cl = tfidf_cl.transform(df["instruction"].str.lower())
df["_sim"] = np.nan_to_num(1.0 - paired_cosine_distances(X_res_cl, X_jd_cl), nan=0.0)

X_num_cl = StandardScaler().fit_transform(df[["word_count", "_skill_d", "_exp", "_sim"]])
X_cl_comb = hstack([X_res_cl, csr_matrix(X_num_cl)]).tocsr()

# الطبقة 5: إزالة ضوضاء التسميات عبر cleanlab (5-fold CV) على كامل البيانات قبل التقسيم (مثل v10)
print("Layer 5: Running cleanlab (5-fold CV) to remove mislabeled resumes...")
le_cl = LabelEncoder()
y_cl = le_cl.fit_transform(df["category"])
clf_cl = LogisticRegression(C=1.5, max_iter=2000, random_state=RANDOM_STATE)
pred_probs_cl = cross_val_predict(clf_cl, X_cl_comb, y_cl, cv=5, method="predict_proba", n_jobs=-1)

issue_idx = find_label_issues(
    labels=y_cl,
    pred_probs=pred_probs_cl,
    return_indices_ranked_by="self_confidence",
    n_jobs=1,
)

# الطبقة 6: حفظ عينة من السير المحذوفة وتقرير الأعداد قبل/بعد التنظيف
dropped_samples = []
for i in issue_idx[:15]:
    dropped_samples.append({
        "True_Label_In_Dataset": le_cl.inverse_transform([y_cl[i]])[0],
        "Model_Predicted": le_cl.inverse_transform([np.argmax(pred_probs_cl[i])])[0],
        "Pred_Confidence": round(float(np.max(pred_probs_cl[i])), 4),
        "Text_Snippet": str(df["cleaned_resume"].iloc[i])[:220],
    })
pd.DataFrame(dropped_samples).to_csv("results/v10_dropped_samples.csv", index=False)

keep_mask = np.ones(len(df), dtype=bool)
keep_mask[issue_idx] = False
print(f"Layer 5: cleanlab flagged and dropped {len(issue_idx)} mislabeled rows ({len(issue_idx)/len(df):.2%}).")
df = df[keep_mask].reset_index(drop=True)

# حماية الحد الأدنى للفئات (>= 30 عينة)
final_counts = df["category"].value_counts()
df = df[df["category"].isin(final_counts[final_counts >= MIN_SAMPLES].index)].reset_index(drop=True)

counts_after_clean = df["category"].value_counts().rename("After_Cleanlab")

# تطبيق سقف متوازن موحّد (300 سيرة لكل فئة) قبل التقسيم
print(f"Layer 6: Capping oversized classes to max {MAX_TOTAL_SAMPLES_PER_CLASS} resumes total...")
capped_parts = []
for cat, group in df.groupby("category"):
    if len(group) > MAX_TOTAL_SAMPLES_PER_CLASS:
        group = group.sample(n=MAX_TOTAL_SAMPLES_PER_CLASS, random_state=RANDOM_STATE)
        if cat == "IT & Tech" and "raw_category" in group.columns:
            print("\nIT & Tech Sub-category Counts (random cap 300):")
            print(group["raw_category"].value_counts().to_string())
    capped_parts.append(group)

df = (
    pd.concat(capped_parts, ignore_index=True)
    .sample(frac=1.0, random_state=RANDOM_STATE)
    .reset_index(drop=True)
)

counts_after_cap = df["category"].value_counts().rename("After_Cap_300")
audit_df = pd.concat([counts_before_clean, counts_after_clean, counts_after_cap], axis=1).fillna(0).astype(int)
audit_df["Dropped_By_Cleanlab"] = audit_df["Before_Cleaning"] - audit_df["After_Cleanlab"]
audit_df.to_csv("results/v10_cleaning_audit.csv")
print(f"Saved cleaning audit -> results/v10_cleaning_audit.csv | Remaining: {len(df)} rows across {df['category'].nunique()} classes")

df = df.drop(columns=["raw_category", "word_count", "_skill_d", "_exp", "_sim"], errors="ignore")

# التقسيم الصارم: 70% تدريب، 15% تحقق، 15% اختبار (مع الحفاظ على نسب الفئات)
print("3. Splitting dataset into Train (70%), Validation (15%), and Test (15%)...")
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["category"],
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["category"],
)

train_df.to_parquet("train.parquet", index=False)
val_df.to_parquet("val.parquet", index=False)
test_df.to_parquet("test.parquet", index=False)

print("\n--- v10 Split Summary (11 Classes) ---")
print(f"Train set:      {len(train_df)} rows ({len(train_df)/len(df):.1%})")
print(f"Validation set: {len(val_df)} rows ({len(val_df)/len(df):.1%})")
print(f"Test set:       {len(test_df)} rows ({len(test_df)/len(df):.1%})")
print(f"Total classes:  {train_df['category'].nunique()}")
print("\nFinal Class Counts (Before Split):")
print(df["category"].value_counts().to_string())
import pandas as pd

# قراءة الملف المحلي المحفوظ مسبقاً
df = pd.read_parquet("resumes_raw.parquet")

print(f"Dataset shape (rows, columns): {df.shape}")
print("Columns:", df.columns.tolist())

# فحص القيم الفارغة والصفوف المكررة
print("\n--- Missing (Null) Values ---")
print(df.isnull().sum())

print("\n--- Duplicated Rows ---")
print(df.duplicated().sum())

# عرض عينة مختصرة من الصف الأول لكل عمود
print("\n--- Sample Row (First Entry) ---")
for col in df.columns:
    print(f"[{col}]: {str(df[col].iloc[0])[:250]}...\n")

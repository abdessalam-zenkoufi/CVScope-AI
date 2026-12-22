from datasets import load_dataset
import pandas as pd

# تحميل مجموعة البيانات من منصة Hugging Face
print("Downloading dataset from Hugging Face...")
dataset = load_dataset("InferencePrince555/Resume-Dataset")

# تحويل البيانات إلى جدول وحفظها محلياً بصيغة Parquet
df = pd.DataFrame(dataset['train'])
df.to_parquet("resumes_raw.parquet", index=False)

print(f"Saved successfully! Total rows: {len(df)}")

import pandas as pd
import re

df = pd.read_parquet("resumes_raw.parquet")

# دالة لاستخراج اسم الوظيفة من جملة instruction
def extract_category(text):
    if not isinstance(text, str):
        return "Unknown"
    # البحث عن النص الواقع بين "for a/an" وكلمة "Job"
    match = re.search(r"for\s+(?:a|an)\s+(.*?)\s+Job", text, re.IGNORECASE)
    if match:
        return match.group(1).strip().title()
    return text.strip()

df['category'] = df['instruction'].apply(extract_category)

print(f"Total unique categories extracted: {df['category'].nunique()}")
print("\n--- Top 20 Categories ---")
print(df['category'].value_counts().head(20))

print("\n--- Bottom 15 Categories (Rarest) ---")
print(df['category'].value_counts().tail(15))

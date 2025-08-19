# clean_features_mild.py
import pandas as pd
import os, sys
fn = "features_labels.csv"
out = "features_labels_clean_mild.csv"

if not os.path.exists(fn):
    print("File not found:", fn); sys.exit(1)

df = pd.read_csv(fn)
print("Original shape:", df.shape)

# إزالة الصفوف التي فيها كل القيم المهمة صفرية
cols_check = ["ear_mean","pitch","yaw","roll"]
existing = [c for c in cols_check if c in df.columns]
mask_not_all_zero = ~((df[existing] == 0).all(axis=1))
df = df[mask_not_all_zero]
print("After removing all-zero rows:", df.shape)

# لف الزوايا إلى النطاق [-180, 180]
def wrap_angle(s):
    s = pd.to_numeric(s, errors='coerce').fillna(0.0)
    return ((s + 180) % 360) - 180

for a in ["pitch","yaw","roll"]:
    if a in df.columns:
        df[a] = wrap_angle(df[a])

# احفظ
df.to_csv(out, index=False)
print("Saved to", out)
print(df['label'].value_counts())
print(df.head(10).to_string(index=False))

import pandas as pd
import numpy as np

df = pd.read_csv("features_labels.csv")

print("Original shape:", df.shape)
# 1) احذف الصفوف التي كل القيم فيها صفرية (خطأ في الكشف)
mask_not_all_zero = ~((df[["ear_mean","pitch","yaw","roll"]]==0).all(axis=1))
df = df[mask_not_all_zero]
print("After removing all-zero rows:", df.shape)

# 2) إصلاح انحرافات الزوايا: نحول الزاوية إلى نطاق [-180,180]
def wrap_angle_series(s):
    # نحول إلى float ثم نضعها في النطاق -180..180
    s = s.astype(float)
    s = ((s + 180) % 360) - 180
    return s

df["pitch"] = wrap_angle_series(df["pitch"])
df["yaw"]   = wrap_angle_series(df["yaw"])
df["roll"]  = wrap_angle_series(df["roll"])

# 3) (اختياري) إزالة القيم الشاذة الشديدة بعد التصحيح — مثلاً إذا كانت abs>100 => إزالتها
df = df[ (df["pitch"].abs() <= 100) & (df["yaw"].abs() <= 100) & (df["roll"].abs() <= 100) ]
print("After clipping outliers (|angle|<=100):", df.shape)

# 4) حفظ نسخة نظيفة
df.to_csv("features_labels_clean.csv", index=False)
print("Saved features_labels_clean.csv")

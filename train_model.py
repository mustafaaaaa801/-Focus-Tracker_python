"""
train_model.py
يتوقع وجود features_labels.csv من collect_data.py
ينتج ملف model.joblib
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

df = pd.read_csv("features_labels.csv")
# تنظيف: إزالة الصفوف الناقصة أو القيم الصفرية غير المعقولة
df = df.dropna()
# بعض مرات pitch/yaw قد تكون 0 إذا لم يحسب، نحتفظ لكنها قد تؤثر؛ يمكن فلترة إن أردت:
df = df[(df["ear_mean"] > 0) & (abs(df["pitch"]) < 1000)]

X = df[["ear_left","ear_right","ear_mean","pitch","yaw","roll"]].values
y = df["label"].values

# ترميز النص إلى أرقام (sklearn يتعامل مع النص عادة لكنه يعمل هنا)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# حفظ النموذج والـ LabelEncoder
joblib.dump({"model": clf, "label_encoder": le}, "model.joblib")
print("Saved model to model.joblib")

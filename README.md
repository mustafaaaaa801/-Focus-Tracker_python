# Focus Tracker / متتبع التركيز

## Description / الوصف
Focus Tracker is a Python-based application that detects whether a user is focused or distracted using webcam input and head/eye movement analysis. The system leverages machine learning to classify focus states. Sample training data is included.

متتبع التركيز هو تطبيق بلغة Python يكشف ما إذا كان المستخدم مركزًا أو مشتتًا باستخدام كاميرا الويب وتحليل حركة الرأس والعينين. يستخدم التطبيق التعلم الآلي لتصنيف حالات التركيز. البيانات التدريبية متوفرة ضمن المشروع.

---

## Features / الميزات
- Real-time focus detection using webcam.
- Head pose and eye aspect ratio analysis.
- Machine learning model for classification.
- Includes sample training dataset.

- كشف التركيز في الوقت الفعلي باستخدام كاميرا الويب.
- تحليل وضع الرأس ونسبة العين.
- نموذج تعلم آلي للتصنيف.
- يحتوي على بيانات تدريبية نموذجية.

---

## Requirements / المتطلبات
- Python 3.8+
- OpenCV
- Mediapipe
- TensorFlow / TensorFlow Lite
- scikit-learn
- pandas
- numpy

- Python 3.8+
- مكتبات: OpenCV، Mediapipe، TensorFlow / TensorFlow Lite، scikit-learn، pandas، numpy

---

## Installation / التثبيت
```bash
# Clone the repository
git clone https://github.com/username/focus_tracker.git
cd focus_tracker

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
Usage / الاستخدام

Prepare your webcam.

Train the model (optional) using the provided training data.

python clean.py
python train_model.py


Run the focus tracker:

python focus_tracker_ml.py


جهز كاميرا الويب الخاصة بك.

درب النموذج (اختياري) باستخدام البيانات التدريبية المتوفرة:

python clean.py
python train_model.py


شغّل برنامج تتبع التركيز:

python focus_tracker_ml.py


# Install dependencies
pip install -r requirements.txt

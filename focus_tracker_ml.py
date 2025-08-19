# focus_tracker_ml.py (fixed)
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from collections import deque
import os

# تحميل النموذج (يحاول model.joblib ثم focus_model.pkl ثم model_quick.joblib)
MODEL_FILES = ["model.joblib", "focus_model.pkl", "model_quick.joblib"]
model_path = next((p for p in MODEL_FILES if os.path.exists(p)), None)
if model_path is None:
    raise FileNotFoundError("Could not find any model file. Expected one of: " + ", ".join(MODEL_FILES))

data = joblib.load(model_path)
# data could be either a sklearn estimator or a dict {"model":..., "label_encoder":..., "feature_columns":...}
if isinstance(data, dict):
    clf = data.get("model") or data.get("clf") or data.get("estimator")
    label_encoder = data.get("label_encoder", None)
    feature_columns = data.get("feature_columns", ["ear_left","ear_right","ear_mean","pitch","yaw","roll"])
else:
    clf = data
    label_encoder = None
    feature_columns = ["ear_left","ear_right","ear_mean","pitch","yaw","roll"]

if clf is None:
    raise RuntimeError("Loaded model object is None")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# 3D model points for head pose estimation (same as used when collecting)
model_points = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype="double")
dist_coeffs = np.zeros((4,1))

def ear(eye_landmarks):
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def get_head_pose(face_landmarks, img_w, img_h):
    """
    Fixed get_head_pose: uses global model_points and dist_coeffs (not self.*).
    Returns (pitch, yaw, roll) in degrees or None on failure.
    """
    try:
        image_points = np.zeros((6,2), dtype="double")
        image_points[0] = [face_landmarks.landmark[1].x * img_w, face_landmarks.landmark[1].y * img_h]  # Nose tip
        image_points[1] = [face_landmarks.landmark[152].x * img_w, face_landmarks.landmark[152].y * img_h]  # Chin
        image_points[2] = [face_landmarks.landmark[33].x * img_w, face_landmarks.landmark[33].y * img_h]  # Left eye left corner
        image_points[3] = [face_landmarks.landmark[263].x * img_w, face_landmarks.landmark[263].y * img_h]  # Right eye right corner
        image_points[4] = [face_landmarks.landmark[61].x * img_w, face_landmarks.landmark[61].y * img_h]  # Left mouth corner
        image_points[5] = [face_landmarks.landmark[291].x * img_w, face_landmarks.landmark[291].y * img_h]  # Right mouth corner

        focal_length = img_w
        center = (img_w / 2, img_h / 2)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype="double"
        )

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return None

        rmat, _ = cv2.Rodrigues(rotation_vector)
        proj_mat = np.hstack((rmat, translation_vector))
        # decomposeProjectionMatrix returns angles (in degrees)
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_mat)
        pitch = float(euler_angles[0])
        yaw   = float(euler_angles[1])
        roll  = float(euler_angles[2])
        # wrap angles into [-180,180]
        def wrap(a):
            return ((a + 180) % 360) - 180
        return wrap(pitch), wrap(yaw), wrap(roll)
    except Exception as e:
        # debug print if needed
        # print("get_head_pose error:", e)
        return None

# smoothing window
SMOOTHING_WINDOW = 7
pred_window = deque(maxlen=SMOOTHING_WINDOW)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    img_h, img_w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    ear_l = ear_r = ear_m = 0.0
    pitch = yaw = roll = 0.0
    pred_label = "NoFace"

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        left_eye_indices = [362,385,387,263,373,380]
        right_eye_indices = [33,160,158,133,153,144]
        left_eye = np.array([[face_landmarks.landmark[i].x*img_w, face_landmarks.landmark[i].y*img_h] for i in left_eye_indices])
        right_eye = np.array([[face_landmarks.landmark[i].x*img_w, face_landmarks.landmark[i].y*img_h] for i in right_eye_indices])
        ear_l = ear(left_eye); ear_r = ear(right_eye); ear_m = (ear_l + ear_r)/2.0

        hp = get_head_pose(face_landmarks, img_w, img_h)
        if hp:
            pitch, yaw, roll = hp

        feat = np.array([[ear_l, ear_r, ear_m, pitch, yaw, roll]])
        try:
            # If label encoder exists in model.joblib, use it; otherwise classifier predicts labels directly
            if label_encoder is not None and hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(feat)[0]
                idx = np.argmax(proba)
                pred_label = label_encoder.inverse_transform([idx])[0]
            else:
                pred_label = clf.predict(feat)[0]
        except Exception as e:
            pred_label = "Err"

        pred_window.append(pred_label)
        if len(pred_window) > 0:
            final_label = max(set(pred_window), key=pred_window.count)
        else:
            final_label = pred_label

        cv2.putText(frame, f"Pred: {final_label}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
        cv2.putText(frame, f"EAR:{ear_m:.2f}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)
        cv2.putText(frame, f"Pitch:{pitch:.1f} Yaw:{yaw:.1f}", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
    else:
        final_label = "NoFace"
        cv2.putText(frame, f"No face detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)

    cv2.imshow("Focus Tracker ML", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()

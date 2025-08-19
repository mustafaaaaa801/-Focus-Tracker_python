"""
collect_data.py (improved)
اضغط 'f' لحفظ إطار مُعلّم Focused، 'd' لحفظ Distracted، 'q' للخروج.
يعتمد على MediaPipe Face Mesh ويخزن ملف features_labels.csv
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import os

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

model_points = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype="double")

def ear(eye_landmarks):
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def get_head_pose(face_landmarks, img_w, img_h):
    try:
        image_points = np.array([
            (face_landmarks.landmark[1].x * img_w,   face_landmarks.landmark[1].y * img_h),
            (face_landmarks.landmark[152].x * img_w, face_landmarks.landmark[152].y * img_h),
            (face_landmarks.landmark[33].x * img_w,  face_landmarks.landmark[33].y * img_h),
            (face_landmarks.landmark[263].x * img_w, face_landmarks.landmark[263].y * img_h),
            (face_landmarks.landmark[61].x * img_w,  face_landmarks.landmark[61].y * img_h),
            (face_landmarks.landmark[291].x * img_w, face_landmarks.landmark[291].y * img_h)
        ], dtype="double")

        focal_length = img_w
        center = (img_w / 2, img_h / 2)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype="double"
        )
        dist_coeffs = np.zeros((4,1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return None

        rmat, _ = cv2.Rodrigues(rotation_vector)
        proj_mat = np.hstack((rmat, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_mat)
        pitch = float(euler_angles[0])  # degrees
        yaw   = float(euler_angles[1])
        roll  = float(euler_angles[2])
        return pitch, yaw, roll
    except Exception:
        return None

OUT_CSV = "features_labels.csv"
if not os.path.exists(OUT_CSV):
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp","ear_left","ear_right","ear_mean","pitch","yaw","roll","label"])

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

count_f = 0
count_d = 0
print("Press 'f' to save Focused, 'd' for Distracted, 'q' to quit.")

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

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        left_eye_indices = [362,385,387,263,373,380]
        right_eye_indices = [33,160,158,133,153,144]
        left_eye = np.array([[face_landmarks.landmark[i].x*img_w, face_landmarks.landmark[i].y*img_h] for i in left_eye_indices])
        right_eye = np.array([[face_landmarks.landmark[i].x*img_w, face_landmarks.landmark[i].y*img_h] for i in right_eye_indices])
        ear_l = ear(left_eye)
        ear_r = ear(right_eye)
        ear_m = (ear_l + ear_r) / 2.0
        hp = get_head_pose(face_landmarks, img_w, img_h)
        if hp:
            pitch, yaw, roll = hp

        cv2.putText(frame, f"EAR:{ear_m:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)
        cv2.putText(frame, f"Pitch:{pitch:.1f} Yaw:{yaw:.1f} Roll:{roll:.1f}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)

    cv2.putText(frame, f"Counts F:{count_f} D:{count_d}", (10,100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)
    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('f') or key == ord('d'):
        label = "Focused" if key == ord('f') else "Distracted"
        with open(OUT_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([time.time(), ear_l, ear_r, ear_m, pitch, yaw, roll, label])
        if label == "Focused":
            count_f += 1
        else:
            count_d += 1
        print(f"Saved {label} — counts F:{count_f} D:{count_d}")

cap.release()
cv2.destroyAllWindows()

import cv2
import json
import torch
import numpy as np
from ultralytics import YOLO
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, accuracy_score, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(PARENT_DIR)
from detector.vgg_classifier import VGGClassifier


# -----------------------------------------------------------
# 설정
# -----------------------------------------------------------
VIDEO_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\fall_accident.mp4"
GT_JSON = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\labels.json"

YOLO_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\yolov8n.pt"
VGG_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\best_vgg_fall.pt"

FRAME_STEP = 1            # 1이면 모든 프레임 평가
FALL_THRESHOLD = 0.7      # VGG 판단 기준

SAVE_DIR = "analysis_video_eval"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------
# 모델 불러오기
# -----------------------------------------------------------
print("[INFO] Loading YOLO + VGG ...")
yolo = YOLO(YOLO_PATH)
vgg = VGGClassifier(VGG_PATH, device)


# -----------------------------------------------------------
# GT JSON 로드
# -----------------------------------------------------------
print("[INFO] Loading GT labels ...")
with open(GT_JSON, "r", encoding="utf-8") as f:
    gt = json.load(f)

# str → int 변환
gt = {int(k): v["label"] for k, v in gt.items()}


# -----------------------------------------------------------
# 비디오 루프
# -----------------------------------------------------------
cap = cv2.VideoCapture(VIDEO_PATH)

preds = []         # 모델 예측값(0/1)
labels = []        # GT
prob_scores = []   # VGG fall 확률
frame_idx = 0

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"[INFO] Total frames: {total_frames}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 프레임 스킵 처리
    if frame_idx % FRAME_STEP != 0:
        frame_idx += 1
        continue

    # GT 없는 프레임 제외
    if frame_idx not in gt:
        frame_idx += 1
        continue

    labels.append(gt[frame_idx])

    # ----------------------
    # YOLO detect
    # ----------------------
    results = yolo(frame, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        # 사람이 없다고 판단 → normal(0)
        preds.append(0)
        prob_scores.append(0.0)
    else:
        # 가장 큰 사람 1명 선택
        areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
        max_idx = int(np.argmax(areas))

        x1, y1, x2, y2 = boxes[max_idx].astype(int)
        roi = frame[y1:y2, x1:x2]

        fall_prob = vgg.predict(roi)
        pred = 1 if fall_prob > FALL_THRESHOLD else 0

        preds.append(pred)
        prob_scores.append(fall_prob)

    frame_idx += 1

cap.release()


# -----------------------------------------------------------
# 성능 평가
# -----------------------------------------------------------
print("\n=== 📊 YOLO+VGG Video Evaluation Result ===")

acc = accuracy_score(labels, preds)
precision = precision_score(labels, preds)
recall = recall_score(labels, preds)
f1 = f1_score(labels, preds)

print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}\n")

print(classification_report(labels, preds, target_names=["normal","fall"]))


# -----------------------------------------------------------
# Confusion Matrix 저장
# -----------------------------------------------------------
cm = confusion_matrix(labels, preds)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["normal", "fall"],
    yticklabels=["normal", "fall"]
)
plt.title("Confusion Matrix (Video Evaluation)")
plt.xlabel("Predicted")
plt.ylabel("GT")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "video_cm.png"), dpi=200)
plt.close()

print(f"[INFO] Confusion Matrix saved → {SAVE_DIR}/video_cm.png")

print("[INFO] Evaluation complete.")

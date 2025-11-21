import cv2
import torch
import numpy as np
from ultralytics import YOLO
from detector.vgg_classifier import VGGClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

VIDEO_PATH = "fall_accident.mp4"
YOLO_PATH = "yolov8n.pt"
VGG_PATH = "best_vgg_fall.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

yolo = YOLO(YOLO_PATH)
vgg = VGGClassifier(VGG_PATH, device)

FRAME_STEP = 5  # every 5 frames
FALL_THRESHOLD = 0.7

# Load GT labels (frame → label)
# Format: CSV (frame_index, label)
# label: 0 normal, 1 fall
gt_labels = {}  # {frame_idx: label}

try:
    with open("video_gt.csv", "r") as f:
        for line in f:
            idx, label = line.strip().split(",")
            gt_labels[int(idx)] = int(label)
except:
    print("[WARN] GT file not found. Only inference will run.")

preds = []
labels = []

cap = cv2.VideoCapture(VIDEO_PATH)
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % FRAME_STEP != 0:
        frame_idx += 1
        continue

    if frame_idx in gt_labels:
        labels.append(gt_labels[frame_idx])

    results = yolo(frame, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        preds.append(0)
    else:
        x1, y1, x2, y2 = boxes[0].astype(int)
        roi = frame[y1:y2, x1:x2]
        prob = vgg.predict(roi)
        preds.append(1 if prob > FALL_THRESHOLD else 0)

    frame_idx += 1

cap.release()

if len(labels) > 0:
    print("\n=== Video Evaluation ===")
    print(classification_report(labels, preds, target_names=["normal", "fall"]))

    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["normal", "fall"],
                yticklabels=["normal", "fall"])
    plt.title("Video Confusion Matrix")
    plt.savefig("analysis_result/video_cm.png", dpi=200)
    plt.close()

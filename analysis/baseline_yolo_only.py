from ultralytics import YOLO
import cv2
import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

VAL_DIR = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

yolo = YOLO("yolov8n.pt")

def classify_by_height(img, model):
    results = model(img, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        return 0    # normal로 처리

    h_list = []
    for (x1,y1,x2,y2) in boxes:
        h_list.append(abs(y2 - y1))

    avg_h = np.mean(h_list)

    return 1 if avg_h < 80 else 0

labels = []
preds = []

import glob, os
for cls_idx, cls_name in enumerate(["fall", "normal"]):
    imgs = glob.glob(os.path.join(VAL_DIR, cls_name, "*"))
    for p in imgs:
        img = cv2.imread(p)
        pred = classify_by_height(img, yolo)
        preds.append(pred)
        labels.append(cls_idx)

precision = precision_score(labels, preds)
recall = recall_score(labels, preds)
f1 = f1_score(labels, preds)

print("YOLO-only Baseline")
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

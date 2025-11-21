import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from detector.vgg_classifier import VGGClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

VAL_DIR = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
YOLO_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\yolov8n.pt"
VGG_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\best_vgg_fall.pt"

SAVE_DIR = "analysis_result_roi"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load YOLO + VGG
yolo = YOLO(YOLO_PATH)
vgg = VGGClassifier(VGG_PATH, device)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ----------------------------------------------------------
# Load images
# ----------------------------------------------------------
image_paths = []
labels = []

for cls_idx, cls_name in enumerate(["fall", "normal"]):
    cls_folder = os.path.join(VAL_DIR, cls_name)
    for fname in os.listdir(cls_folder):
        if fname.lower().endswith((".jpg", ".png", ".jpeg")):
            image_paths.append(os.path.join(cls_folder, fname))
            labels.append(cls_idx)

# ----------------------------------------------------------
# Run ROI-based evaluation
# ----------------------------------------------------------
preds = []
probs = []

for i, path in enumerate(image_paths):
    img = cv2.imread(path)

    # YOLO detect
    results = yolo(img, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()

    # Case 1. If YOLO fails → fall로 판단 X (default normal)
    if len(boxes) == 0:
        preds.append(0)
        probs.append(0)
        continue

    # If person detected: use ROI
    x1, y1, x2, y2 = boxes[0].astype(int)
    roi = img[y1:y2, x1:x2]

    prob = vgg.predict(roi)
    pred = 1 if prob > 0.5 else 0

    preds.append(pred)
    probs.append(prob)

# ----------------------------------------------------------
# Metrics
# ----------------------------------------------------------
precision = precision_score(labels, preds)
recall = recall_score(labels, preds)
f1 = f1_score(labels, preds)

print("\n=== ROI-based VGG Evaluation ===")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}\n")

print(classification_report(labels, preds, target_names=["fall", "normal"]))

# Confusion Matrix
cm = confusion_matrix(labels, preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["fall", "normal"],
            yticklabels=["fall", "normal"])
plt.title("Confusion Matrix (ROI VGG)")
plt.savefig(os.path.join(SAVE_DIR, "cm_roi_vgg.png"), dpi=200)
plt.close()

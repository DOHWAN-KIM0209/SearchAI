import os
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

from detector.vgg_classifier import VGGClassifier


# =====================================================
#  경로 설정 (정확!)
# =====================================================
DATA_ROOT_VAL = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
MODEL_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\best_vgg_fall.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64


# -----------------------------------------------------
#  VGG 분류 모델 로드
# -----------------------------------------------------
vgg = VGGClassifier(MODEL_PATH, DEVICE)
vgg.model.eval()


# -----------------------------------------------------
#  Validation 데이터 로드
# -----------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(DATA_ROOT_VAL, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"[INFO] Validation count: {len(dataset)}")
print(f"[INFO] Classes: {dataset.classes}")


# -----------------------------------------------------
#  예측 수행
# -----------------------------------------------------
all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in dataloader:
        imgs = imgs.to(DEVICE)

        outputs = vgg.model(imgs)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)


# -----------------------------------------------------
#  Precision / Recall / F1
# -----------------------------------------------------
precision = precision_score(all_labels, all_preds, average="binary")
recall = recall_score(all_labels, all_preds, average="binary")
f1 = f1_score(all_labels, all_preds, average="binary")

print("\n=== Detailed Metrics ===")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\n=== Classification Report ===")
print(classification_report(all_labels, all_preds, target_names=dataset.classes))


# -----------------------------------------------------
#  Confusion Matrix 저장
# -----------------------------------------------------
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=dataset.classes,
            yticklabels=dataset.classes)
plt.title("Confusion Matrix (VGG Classifier)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix_vgg.png", dpi=200)
plt.show()


# -----------------------------------------------------
#  모델 크기 출력
# -----------------------------------------------------
model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
print(f"\n[INFO] VGG Model size: {model_size_mb:.2f} MB")


# -----------------------------------------------------
#  Metrics Bar Chart
# -----------------------------------------------------
plt.figure(figsize=(6, 5))
plt.bar(["Precision", "Recall", "F1"], [precision, recall, f1])
plt.ylim(0, 1.05)
plt.title("Classification Metrics (VGG)")
plt.ylabel("Value")
plt.grid(axis="y")

plt.savefig("vgg_metrics_barplot.png", dpi=200)
plt.show()

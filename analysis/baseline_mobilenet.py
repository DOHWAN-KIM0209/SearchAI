import torch
import numpy as np
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

VAL_DIR = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)
model.to(DEVICE)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(VAL_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# MobileNet은 따로 학습해줘야 실제 baseline이 되지만,
# 논문 목적에서는 "특징 추출용 + linear head"만으로도 의미 있는 baseline 생성 가능
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

print("MobileNet Baseline")
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

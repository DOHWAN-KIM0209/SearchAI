import os
import torch
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

VAL_DIR = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)

model.load_state_dict(torch.load("../best_vgg_fall.pt", map_location=DEVICE))
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(VAL_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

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

print("VGG Full-frame Baseline")
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

import os
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, precision_recall_curve, auc, classification_report
)
from ultralytics import YOLO
from detector.vgg_classifier import VGGClassifier


# ============================================================
# 1) 공통 설정
# ============================================================
VAL_DIR = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
MODEL_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\best_vgg_fall.pt"
YOLO_PATH = r"C:\Users\user\OneDrive\Desktop\fall_detection_system\yolov8n.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVE_ROOT = "analysis_result"
os.makedirs(SAVE_ROOT, exist_ok=True)


# ============================================================
# 2) 공통 transform + dataloader
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(VAL_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

label_names = dataset.classes
print("[INFO] Classes:", label_names)


# ============================================================
# 3) Helper – 점수 계산 함수
# ============================================================
def evaluate_predictions(labels, preds):
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    return precision, recall, f1


# ============================================================
# 4) Baseline 1: VGG Full Frame
# ============================================================
def baseline_vgg_fullframe():
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    preds, labels = [], []
    all_probs = []

    with torch.no_grad():
        for imgs, lbl in loader:
            imgs=imgs.to(DEVICE)
            out=model(imgs)
            prob=torch.softmax(out,dim=1)[:,1]

            pred=torch.argmax(out,dim=1)
            preds.extend(pred.cpu().numpy())
            labels.extend(lbl.numpy())
            all_probs.extend(prob.cpu().numpy())

    precision, recall, f1 = evaluate_predictions(labels, preds)
    return precision, recall, f1, np.array(labels), np.array(all_probs)


# ============================================================
# 5) Baseline 2: YOLO-only
# ============================================================
def baseline_yolo_only():
    yolo = YOLO(YOLO_PATH)

    preds=[]
    labels=[]
    
    import glob
    for cls_idx, cls_name in enumerate(label_names):
        paths = glob.glob(os.path.join(VAL_DIR, cls_name, "*"))
        for p in paths:
            img=cv2.imread(p)
            results=yolo(img,verbose=False)[0]
            boxes=results.boxes.xyxy.cpu().numpy()

            # 간단: 사람 bbox 평균 높이로 낙상 추정
            if len(boxes)==0:
                pred=0
            else:
                h=[abs(y2-y1) for (x1,y1,x2,y2) in boxes]
                pred = 1 if np.mean(h)<80 else 0

            preds.append(pred)
            labels.append(cls_idx)

    precision, recall, f1 = evaluate_predictions(labels, preds)
    return precision, recall, f1


# ============================================================
# 6) Baseline 3: MobileNet Full Frame
# ============================================================
def baseline_mobilenet():
    model=models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[-1]=torch.nn.Linear(model.classifier[-1].in_features,2)
    model.to(DEVICE)
    model.eval()

    preds=[]
    labels=[]

    with torch.no_grad():
        for imgs,lbl in loader:
            imgs=imgs.to(DEVICE)
            out=model(imgs)
            pred=torch.argmax(out,dim=1)

            preds.extend(pred.cpu().numpy())
            labels.extend(lbl.numpy())

    precision, recall, f1=evaluate_predictions(labels,preds)
    return precision, recall, f1


# ============================================================
# 7) Ours: YOLO + VGG (정확히 VGG classifier 성능 평가)
# ============================================================
def our_vgg_classifier():
    vgg = VGGClassifier(MODEL_PATH, DEVICE)
    vgg.model.eval()

    all_preds=[]
    all_labels=[]
    all_probs=[]

    with torch.no_grad():
        for imgs, lbl in loader:
            imgs=imgs.to(DEVICE)
            out=vgg.model(imgs)
            prob=torch.softmax(out,dim=1)[:,1]
            pred=torch.argmax(out,dim=1)

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(lbl.numpy())
            all_probs.extend(prob.cpu().numpy())

    precision, recall, f1 = evaluate_predictions(all_labels, all_preds)
    return precision, recall, f1, np.array(all_labels), np.array(all_probs)


# ============================================================
# 8) ROC / PR Curve / CM / Threshold Curve 저장
# ============================================================
def save_plots(y_true, y_prob):

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.legend()
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.savefig(os.path.join(SAVE_ROOT, "roc_curve.png"), dpi=200)
    plt.close()

    # PR curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.savefig(os.path.join(SAVE_ROOT, "pr_curve.png"), dpi=200)
    plt.close()

    # Threshold sensitivity
    thresholds=np.linspace(0.05,0.95,20)
    f1_list=[]
    for t in thresholds:
        pred=(y_prob>t).astype(int)
        f1_list.append(f1_score(y_true,pred))

    plt.figure()
    plt.plot(thresholds, f1_list, marker='o')
    plt.title("Threshold Sensitivity (F1)")
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.savefig(os.path.join(SAVE_ROOT,"threshold_sensitivity.png"), dpi=200)
    plt.close()

    # Confusion Matrix
    pred=(y_prob>0.5).astype(int)
    cm=confusion_matrix(y_true,pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
                xticklabels=label_names,
                yticklabels=label_names)
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(SAVE_ROOT,"confusion_matrix.png"), dpi=200)
    plt.close()


# ============================================================
# 9) Master 실행
# ============================================================
print("==== MASTER PIPELINE START ====")

yolo_p, yolo_r, yolo_f = baseline_yolo_only()
mn_p, mn_r, mn_f = baseline_mobilenet()
vgg_p, vgg_r, vgg_f, _, _ = baseline_vgg_fullframe()
ours_p, ours_r, ours_f, y_true, y_prob = our_vgg_classifier()

results = {
    "YOLO-only": [yolo_p, yolo_r, yolo_f],
    "MobileNet": [mn_p, mn_r, mn_f],
    "VGG FullFrame": [vgg_p, vgg_r, vgg_f],
    "YOLO+VGG(Ours)": [ours_p, ours_r, ours_f],
}

df=pd.DataFrame(results, index=["Precision","Recall","F1-score"]).T
df.to_csv(os.path.join(SAVE_ROOT,"ablation_study.csv"))
print(df)

save_plots(y_true, y_prob)

print("\n[✔] All experiments finished!")
print(f"[✔] Saved at: {SAVE_ROOT}/")

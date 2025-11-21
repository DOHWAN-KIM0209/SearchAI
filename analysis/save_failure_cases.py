import os
import shutil
import cv2

SRC_DIR = r"C:\Users\user\OneDrive\Desktop\1.데이터\Validation_split\val"
FAIL_DIR = "analysis_result/fail_cases"

os.makedirs(FAIL_DIR, exist_ok=True)

for i, (label, pred, path) in enumerate(zip(all_labels, all_preds, image_paths)):
    if label != pred:
        dst = os.path.join(FAIL_DIR, f"wrong_{i}.jpg")
        shutil.copy(path, dst)

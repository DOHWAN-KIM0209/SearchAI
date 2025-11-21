import os
import json
import shutil

RAW_DIR = "data_crops/raw"
LABELED_DIR = "data_crops/labeled"
os.makedirs(LABELED_DIR, exist_ok=True)

NORMAL_DIR = os.path.join(LABELED_DIR, "normal")
FALL_DIR   = os.path.join(LABELED_DIR, "fall")
os.makedirs(NORMAL_DIR, exist_ok=True)
os.makedirs(FALL_DIR, exist_ok=True)

GT_DIR = "fall_accident_video/gt_label"  # GT JSON 폴더


def extract_frame_num(filename):
    # filename example: f123_pid2.jpg → frame_num = 123
    return int(filename.split("_")[0].replace("f", ""))


def label_crops(video_raw_folder):
    vid_name = os.path.basename(video_raw_folder)
    gt_path = os.path.join(GT_DIR, vid_name + "_labels.json")

    if not os.path.exists(gt_path):
        print(f"[WARN] GT not found for {vid_name}")
        return

    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    for fname in os.listdir(video_raw_folder):
        if not fname.endswith(".jpg"):
            continue

        frame_num = extract_frame_num(fname)
        label = gt[str(frame_num)]["label"]  # 0 or 1

        src = os.path.join(video_raw_folder, fname)
        dst = os.path.join(NORMAL_DIR if label == 0 else FALL_DIR, f"{vid_name}_{fname}")

        shutil.copy(src, dst)

    print(f"[✔] Labeled crops created for {vid_name}")


if __name__ == "__main__":
    for subdir in os.listdir(RAW_DIR):
        video_path = os.path.join(RAW_DIR, subdir)
        if os.path.isdir(video_path):
            label_crops(video_path)

import os
import cv2
import torch
from detector.yolo_detector import YOLODetector

# 저장 위치
SAVE_DIR = "data_crops/raw"
os.makedirs(SAVE_DIR, exist_ok=True)

# YOLO Detector
yolo = YOLODetector()
MARGIN = 25   # bbox 확대

def save_roi_crops(video_path):
    cap = cv2.VideoCapture(video_path)
    vid_name = os.path.splitext(os.path.basename(video_path))[0]

    save_subdir = os.path.join(SAVE_DIR, vid_name)
    os.makedirs(save_subdir, exist_ok=True)

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = yolo.detect(frame)  # {pid, bbox, center}

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]

            # margin 적용
            x1 = max(0, x1 - MARGIN)
            y1 = max(0, y1 - MARGIN)
            x2 = min(frame.shape[1], x2 + MARGIN)
            y2 = min(frame.shape[0], y2 + MARGIN)

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            save_path = os.path.join(save_subdir, f"f{frame_id}_pid{det['pid']}.jpg")
            cv2.imwrite(save_path, roi)

        frame_id += 1

    cap.release()
    print(f"[✔] ROI saved → {save_subdir}")


if __name__ == "__main__":
    VIDEO_FOLDER = "fall_accident_video"
    for fname in os.listdir(VIDEO_FOLDER):
        if fname.endswith(".mp4"):
            save_roi_crops(os.path.join(VIDEO_FOLDER, fname))

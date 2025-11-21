import os
import json
import cv2
import torch
from detector.vgg_classifier import VGGClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ====================
# VGG 모델 로드
# ====================
vgg = VGGClassifier("best_vgg_fall.pt", DEVICE)


# ====================
# 1) 단일 영상에서 모델이 낙상이 있는지 판별 (is_fall=0/1)
# ====================
def run_model_on_video(video_path):
    cap = cv2.VideoCapture(video_path)

    event_pred = 0  # 기본값: 정상(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # VGG는 전체 frame 기반으로 평가해야 한다
        pred_label = vgg.predict(frame)

        if pred_label == 1:  # fall 감지
            event_pred = 1
            break

    cap.release()
    return event_pred


# ====================
# 2) GT에서 영상에 낙상 이벤트 존재하는지 판별 (is_fall=0/1)
# ====================
def load_gt_event(gt_path):
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    # 하나라도 fall 라벨이 있으면 fall event로 인정
    for item in gt.values():
        if item["label"] == 1:
            return 1

    return 0  # fall 없음 → 정상 이벤트


# ====================
# 3) 이벤트 기반 평가 (결과를 is_fall 체계로만 사용)
# ====================
def evaluate_event_level(video_list):

    TP = FP = FN = TN = 0

    for video_path, gt_path in video_list:
        print(f"\n[INFO] Evaluating {video_path}")

        pred_event = run_model_on_video(video_path)  # 0/1
        gt_event = load_gt_event(gt_path)            # 0/1

        print(f"GT is_fall   : {gt_event}")
        print(f"Pred is_fall : {pred_event}")

        if gt_event == 1 and pred_event == 1:
            TP += 1
        elif gt_event == 1 and pred_event == 0:
            FN += 1
        elif gt_event == 0 and pred_event == 1:
            FP += 1
        elif gt_event == 0 and pred_event == 0:
            TN += 1

    # 최종 지표 계산
    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy = (TP + TN) / (TP + TN + FP + FN)

    print("\n====== 📊 Event-level Summary (is_fall 기반) ======")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    return accuracy, precision, recall, f1


# ====================
# 4) 실행부 (전체 평가)
# ====================
if __name__ == "__main__":

    print("[INFO] Loading models...")

    # 평가 대상 영상 + GT json 리스트
    video_list = [
        (
            "fall_accident_video/fall_accident1.mp4",
            "fall_accident_video/gt_label/fall_accident1_labels.json"
        ),
        (
            "fall_accident_video/fall_accident2.mp4",
            "fall_accident_video/gt_label/fall_accident2_labels.json"
        ),
        (
            "fall_accident_video/fall_accident3.mp4",
            "fall_accident_video/gt_label/fall_accident3_labels.json"
        ),
        (
            "fall_accident_video/fall_accident4.mp4",
            "fall_accident_video/gt_label/fall_accident4_labels.json"
        ),
    ]

    print("\n[INFO] Start Event-level Evaluation...")
    evaluate_event_level(video_list)

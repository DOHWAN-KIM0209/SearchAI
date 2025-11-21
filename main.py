import cv2
import torch
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# YOLO로 사람을 검출하는 모듈
from detector.yolo_detector import YOLODetector   
# VGG로 낙상 여부를 분류하는 모듈
from detector.vgg_classifier import VGGClassifier   


# ------------------------------------------------------
#  한글 텍스트 박스를 그리기 위한 Utility 함수
# ------------------------------------------------------
FONT_PATH = r"C:\Windows\Fonts\malgun.ttf"   # Windows 기본 한글 폰트 경로

def draw_korean_text_box_bgr(img_bgr, text, xy, font_size=32,
                             box_color=(0,0,0,160), text_color=(255,255,255)):
    """
    OpenCV는 한글을 기본적으로 지원하지 않아,
    PIL(Pillow)로 RGBA 텍스트 박스를 생성한 뒤 다시 BGR 이미지로 변환하는 방식.

    img_bgr : OpenCV 이미지(BGR)
    text    : 표시할 문자열
    xy      : 텍스트 위치 (left, top)
    """
    font = ImageFont.truetype(FONT_PATH, font_size)   # 한글 폰트 로드

    # OpenCV → PIL (BGR → RGB)
    img_rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_base = Image.fromarray(img_rgba).convert("RGBA")

    # 투명한 overlay 영역 생성 (텍스트 박스를 그릴 영역)
    overlay = Image.new("RGBA", pil_base.size, (0,0,0,0))
    draw = ImageDraw.Draw(overlay)

    # 텍스트 크기를 계산하여 박스 영역 구함
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    x0, y0, x1, y1 = bbox
    pad = 12  # 박스 여백

    # 반투명한 박스 생성
    draw.rectangle((x0-pad, y0-pad, x1+pad, y1+pad), fill=box_color)

    # 텍스트 렌더링
    draw.text((x, y), text, font=font, fill=text_color)

    # base + overlay 합성
    merged = Image.alpha_composite(pil_base, overlay)

    # PIL → OpenCV (RGB → BGR)
    return cv2.cvtColor(np.array(merged), cv2.COLOR_RGB2BGR)



# ------------------------------------------------------
#  MAIN 실행 부분
# ------------------------------------------------------

# GPU가 있으면 CUDA 사용, 없으면 CPU 사용
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# YOLO 객체 검출기 초기화 (사람 bbox 출력)
yolo = YOLODetector()

# VGG 낙상 분류 모델 초기화 ("best_vgg_fall.pt" 가중치 로드)
vgg = VGGClassifier("best_vgg_fall.pt", device)

# 분석할 영상 파일 경로
VIDEO_PATH = "C:\\Users\\user\\OneDrive\\Desktop\\fall_detection_system\\fall_accident_video\\fall_accident4.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

# VGG fall 판정 기준값 (0~1)
# 0.7 이상이면 낙상이라고 판단
FALL_THRESHOLD = 0.70

# 낙상이 감지되면 10초 동안 "낙상 사고 발생" 유지
KEEP_DURATION = 10     

# 전체 시스템의 "전역 낙상 유지 타이머"
# now < global_fall_until 인 동안은 계속 '낙상 사고 발생' 출력
global_fall_until = 0  


# ------------------------------------------------------
#  실시간 영상 처리 루프
# ------------------------------------------------------
while cap.isOpened():

    # 비디오 프레임 읽기 (ret=False면 종료)
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()  # 현재 시각 (초 단위)

    # YOLO로 사람 탐지 → bbox 리스트 반환
    detections = yolo.detect(frame)

    # ------------------------------------------------------
    #  프레임 전체 전역 상태 결정
    # ------------------------------------------------------
    # 현재 시간이 global_fall_until 이전이면 → 낙상 유지 상태
    is_fallen_global = now < global_fall_until
    global_state = "낙상 사고 발생" if is_fallen_global else "정상"


    # ------------------------------------------------------
    #  사람별 처리 (YOLO가 검출한 사람마다 반복)
    # ------------------------------------------------------
    for det in detections:

        x1, y1, x2, y2 = det["bbox"]  # 사람 영역 bbox

        # 사람 영역 ROI 추출
        roi = frame[y1:y2, x1:x2]

        # ROI를 VGG에 입력 → 낙상 확률(fall_prob)
        fall_prob = vgg.predict(roi)

        # threshold 초과면 낙상으로 판단
        is_fall = fall_prob > FALL_THRESHOLD

        # ----------------------------------------------------------
        #  낙상 발생 시 → 전역 타이머 reset
        #  (지금 시각 + 10초 동안 계속 낙상 상태 유지)
        # ----------------------------------------------------------
        if is_fall:
            global_fall_until = now + KEEP_DURATION
            is_fallen_global = True
            global_state = "낙상 사고 발생"

        # bbox 색상은 "전역 상태"에 따라 결정한다.
        # 즉, 한 번 낙상이면 10초간 모든 bbox가 빨강.
        color = (0, 0, 255) if is_fallen_global else (0, 255, 0)

        # 사람 bbox 그리기
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


    # ------------------------------------------------------
    #  왼쪽 상단 상태 텍스트 표시 (정상 or 낙상)
    # ------------------------------------------------------
    frame = draw_korean_text_box_bgr(
        frame,
        global_state,
        (10, 10),        # 화면 좌측 상단 위치
        font_size=38,
        box_color=(255, 0, 0, 180) if is_fallen_global else (0, 128, 0, 180),
        text_color=(255,255,255)
    )

    # 최종 결과 화면 출력
    cv2.imshow("Fall Detection (10 sec Hold)", frame)

    # 'q' 키 입력 시 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ------------------------------------------------------
#  자원 해제
# ------------------------------------------------------
cap.release()
cv2.destroyAllWindows()

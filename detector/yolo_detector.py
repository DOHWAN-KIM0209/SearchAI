import math
from ultralytics import YOLO

class YOLODetector:
    """
    YOLO 기반 사람(Person) 검출 모듈.
    - 영상 프레임에서 사람을 탐지하고,
    - bbox(x1, y1, x2, y2) + 고유한 person_id + 중심점(center)을 반환한다.

    이 클래스는 전체 시스템에서 '사람만 정확하게 찾는 역할'을 담당하며,
    이후 VGGClassifier가 낙상 여부를 판단할 수 있도록 필수 ROI를 제공한다.
    """

    def __init__(self, model_path="yolov8n.pt", conf=0.5):
        """
        YOLO 모델 초기화
        - model_path : 사용할 YOLO 가중치 (기본 = yolov8n, 초경량 모델)
        - conf       : confidence threshold, 너무 낮으면 오탐 증가

        또한 간단한 multi-target tracking을 위해
        - next_person_id      : 새로운 사람이 등장할 때 부여할 ID 번호
        - tracked_persons     : 각 ID에 현재 중심점(CX, CY)을 저장하는 dict
        """

        # YOLO 모델 로드
        self.model = YOLO(model_path)

        # 탐지 신뢰도 threshold
        self.conf = conf

        # COCO dataset 기준 'person' 클래스 ID = 0
        self.person_class_id = 0

        # 현재까지 할당한 가장 큰 person ID
        self.next_person_id = 0

        # 간단한 "tracking-by-distance" 기능
        # key = person_id, value = (center_x, center_y)
        self.tracked_persons = {}


    # --------------------------------------------------------
    #   ID Matching: 동일 인물에게 동일 PID를 부여하는 로직
    # --------------------------------------------------------
    def _assign_id(self, cx, cy):
        """
        새로운 중심점(cx, cy)을 입력받아,
        이전 프레임에 존재하던 사람인지 판단하여 동일한 ID를 유지한다.

        동작 방식:
        - 현재 프레임의 중심점과 tracked_persons의 중심점을 비교
        - 거리가 50픽셀 이하이면 같은 사람으로 판단
        - 그렇지 않으면 새로운 ID 생성

        이 방식은 '가벼운 tracking'으로,
        tracking.py처럼 복잡한 알고리즘 대신,
        real-time 성능과 단순성을 동시에 얻기 위한 구조이다.
        """

        # 기존 트래킹 대상과 비교
        for pid, (px, py) in self.tracked_persons.items():
            dist = math.hypot(cx - px, cy - py)  # 두 중심점 거리 계산

            if dist < 50:                      # 동일 인물로 판단되는 기준(50px)
                self.tracked_persons[pid] = (cx, cy)  # 중심점 업데이트
                return pid

        # 위 조건에 해당하지 않으면 새로운 사람으로 간주
        pid = self.next_person_id
        self.next_person_id += 1
        self.tracked_persons[pid] = (cx, cy)
        return pid


    # --------------------------------------------------------
    #   사람 탐지 (YOLO inference)
    # --------------------------------------------------------
    def detect(self, frame):
        """
        입력된 프레임에서 YOLO를 이용해 사람을 탐지한다.
        반환 형태:
        [
            {
                "pid": 1,                            # 트래킹 ID
                "bbox": (x1, y1, x2, y2),            # bounding box
                "center": (cx, cy)                   # 중심점
            },
            ...
        ]

        전체 시스템에서 main.py가 사용하는 핵심 입력 데이터이다.
        """

        # YOLO 추론
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        boxes = results.boxes

        detections = []

        # 탐지된 객체를 순회
        for box in boxes:

            # 객체 클래스 번호
            cls = int(box.cls[0])

            # person 클래스만 처리
            if cls != self.person_class_id:
                continue

            # bbox 좌표 (float → int)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # 중심점 계산
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # 간단한 tracking: ID 할당
            pid = self._assign_id(cx, cy)

            # 최종 결과 저장
            detections.append({
                "pid": pid,
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy)
            })

        return detections

import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2

class VGGClassifier:
    """
    사람 ROI(잘린 이미지)를 입력받아 '낙상 확률(fall_prob)'을 반환하는 클래스.
    본 클래스는 YOLO가 검출해 준 사람 박스를 기반으로,
    VGG 모델이 해당 박스 내부의 사람이 정상인지 낙상인지 분류하는 기능을 수행한다.
    """

    def __init__(self, model_path, device):
        """
        VGG 분류 모델 초기화:
        - ImageNet으로 사전 학습된 VGG16 불러오기
        - 마지막 분류층을 2개 클래스(normal, fall)에 맞게 수정
        - 학습한 가중치(best_vgg_fall.pt) 로드
        - 추론 모드로 설정(eval)
        - ROI 전처리(transform) 정의
        """

        self.device = device  # CPU 또는 GPU 장치 정보 저장

        # ---------------------------------------------------------
        # 1. ImageNet 사전 학습된 VGG16 모델 불러오기
        # ---------------------------------------------------------
        self.model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

        # ---------------------------------------------------------
        # 2. 마지막 FC Layer 수정 (1000 → 2 클래스)
        #    normal = 0, fall = 1
        # ---------------------------------------------------------
        num_ftrs = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(num_ftrs, 2)

        # ---------------------------------------------------------
        # 3. 학습한 모델 가중치 로드
        #    torch.load로 저장된 .pt 파일 불러오기
        # ---------------------------------------------------------
        self.model.load_state_dict(torch.load(model_path, map_location=device))

        # 모델을 GPU(or CPU)로 이동
        self.model = self.model.to(device)

        # 추론 모드 설정 (Dropout, BN 등 비활성화)
        self.model.eval()

        # ---------------------------------------------------------
        # 4. VGG 입력 전처리(transform)
        #    - BGR → RGB 변환은 predict에서 수행
        #    - 224×224로 resize
        #    - Tensor 변환
        # ---------------------------------------------------------
        self.transform = transforms.Compose([
            transforms.ToPILImage(),       # numpy → PIL
            transforms.Resize((224, 224)), # VGG 입력 크기
            transforms.ToTensor()          # [0,1] 정규화 tensor
        ])


    def predict(self, roi_bgr):
        """
        사람 영역(ROI)을 입력받아 '낙상 확률(fall_prob)'을 반환하는 함수.
        - ROI는 BGR(OpenCV) 형식 → RGB로 변환
        - transform으로 224×224, Tensor 변환
        - 모델 추론 후 softmax로 fall 확률 반환
        """

        # -----------------------------------------------
        # 1. BGR(OpenCV 기본) → RGB(PIL/Tensor 기본)
        # -----------------------------------------------
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

        # -----------------------------------------------
        # 2. VGG 입력 형식으로 변환
        #    (Tensor + batch dimension 추가)
        # -----------------------------------------------
        input_tensor = self.transform(roi_rgb).unsqueeze(0).to(self.device)

        # -----------------------------------------------
        # 3. 모델 추론 (gradient 비활성화)
        # -----------------------------------------------
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)[0]  # [normal_prob, fall_prob]

        # -----------------------------------------------
        # 4. fall class(index=1) 확률만 반환
        # -----------------------------------------------
        return probs[1].item()   # fall_prob

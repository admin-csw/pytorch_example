"""
간단한 PyTorch 이미지 분류 모델
ResNet18을 사용한 예제
"""
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class ImageClassifier:
    """이미지 분류를 위한 PyTorch 모델 래퍼"""
    
    def __init__(self, model_path: str = None, num_classes: int = 1000):
        """
        Args:
            model_path: 저장된 모델 가중치 경로 (None이면 사전 학습된 모델 사용)
            num_classes: 분류할 클래스 수
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # ResNet18 모델 로드
        self.model = models.resnet18(pretrained=True)
        
        # 커스텀 모델이 있다면 로드
        if model_path:
            if num_classes != 1000:
                self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            logger.info(f"Loaded custom model from {model_path}")
        
        self.model.to(self.device)
        self.model.eval()
        
        # 이미지 전처리 파이프라인
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # ImageNet 클래스 레이블 (간단한 예시)
        self.class_labels = self._load_class_labels()
    
    def _load_class_labels(self) -> List[str]:
        """클래스 레이블 로드 (여기서는 간단한 예시)"""
        # 실제로는 파일에서 로드하거나 더 많은 클래스를 정의할 수 있습니다
        return [f"class_{i}" for i in range(1000)]
    
    def preprocess_image(self, image_bytes: bytes) -> torch.Tensor:
        """
        이미지 바이트를 모델 입력 텐서로 변환
        
        Args:
            image_bytes: 이미지 바이트 데이터
            
        Returns:
            전처리된 이미지 텐서
        """
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    @torch.no_grad()
    def predict(self, image_bytes: bytes, top_k: int = 5) -> Dict:
        """
        이미지 분류 예측 수행
        
        Args:
            image_bytes: 이미지 바이트 데이터
            top_k: 상위 k개의 예측 결과 반환
            
        Returns:
            예측 결과 딕셔너리
        """
        try:
            # 이미지 전처리
            image_tensor = self.preprocess_image(image_bytes)
            
            # 추론
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Top-k 결과 추출
            top_probs, top_indices = torch.topk(probabilities, top_k)
            
            # 결과 포맷팅
            predictions = []
            for prob, idx in zip(top_probs[0].cpu().numpy(), top_indices[0].cpu().numpy()):
                predictions.append({
                    "class_id": int(idx),
                    "class_name": self.class_labels[idx],
                    "probability": float(prob)
                })
            
            return {
                "success": True,
                "predictions": predictions
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }


class SimpleModel(nn.Module):
    """간단한 커스텀 PyTorch 모델 예제"""
    
    def __init__(self, input_size: int = 784, hidden_size: int = 128, num_classes: int = 10):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


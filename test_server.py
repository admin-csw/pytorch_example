"""
PyTorch Inference Server 테스트 스크립트
"""
import requests
import sys
from pathlib import Path

SERVER_URL = "http://localhost:8000"


def test_health():
    """헬스 체크 테스트"""
    print("=== Health Check ===")
    try:
        response = requests.get(f"{SERVER_URL}/health")
        response.raise_for_status()
        data = response.json()
        print(f"✓ Status: {data['status']}")
        print(f"✓ Model loaded: {data['model_loaded']}")
        print(f"✓ Device: {data['device']}")
        print()
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False


def test_model_info():
    """모델 정보 테스트"""
    print("=== Model Info ===")
    try:
        response = requests.get(f"{SERVER_URL}/model/info")
        response.raise_for_status()
        data = response.json()
        print(f"✓ Model type: {data['model_type']}")
        print(f"✓ Number of classes: {data['num_classes']}")
        print(f"✓ Device: {data['device']}")
        print(f"✓ Input size: {data['input_size']}")
        print()
        return True
    except Exception as e:
        print(f"❌ Model info failed: {e}")
        return False


def test_predict(image_path: str):
    """이미지 예측 테스트"""
    print("=== Prediction Test ===")
    
    if not Path(image_path).exists():
        print(f"❌ Image file not found: {image_path}")
        print("\n사용법: python test_server.py <image_path>")
        return False
    
    try:
        with open(image_path, "rb") as f:
            files = {"file": (Path(image_path).name, f, "image/jpeg")}
            response = requests.post(
                f"{SERVER_URL}/predict",
                files=files,
                params={"top_k": 5}
            )
            response.raise_for_status()
            data = response.json()
            
        if data["success"]:
            print(f"✓ Prediction successful!")
            print(f"\nTop 5 predictions:")
            for i, pred in enumerate(data["predictions"], 1):
                print(f"  {i}. {pred['class_name']} - {pred['probability']:.4f}")
            print()
            return True
        else:
            print(f"❌ Prediction failed: {data.get('error')}")
            return False
            
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return False


def main():
    """메인 테스트 함수"""
    print("\n" + "="*50)
    print("PyTorch Inference Server Test")
    print("="*50 + "\n")
    
    # 헬스 체크
    if not test_health():
        print("\n서버가 실행 중인지 확인하세요:")
        print("  ./run.sh")
        sys.exit(1)
    
    # 모델 정보
    test_model_info()
    
    # 이미지 예측 (이미지 경로가 제공된 경우)
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        test_predict(image_path)
    else:
        print("💡 이미지 예측을 테스트하려면 이미지 경로를 제공하세요:")
        print("   python test_server.py <image_path>")
        print("\n예시:")
        print("   python test_server.py sample_image.jpg")
    
    print("="*50)
    print("테스트 완료!")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()


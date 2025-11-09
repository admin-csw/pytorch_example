# PyTorch Inference Server

간단한 PyTorch 모델을 사용한 이미지 분류 추론 서버입니다. FastAPI를 기반으로 REST API를 제공합니다.

## 📋 주요 기능

### 이미지 분류
- **PyTorch 기반 이미지 분류**: ResNet18 사전 학습 모델 사용
- **Top-K 예측**: 상위 K개의 예측 결과 반환

### 추천 시스템 (NEW! 🎉)
- **VAE 기반 협업 필터링**: 생성 모델을 사용한 개인화 추천
- **아이템 추천**: 사용자 히스토리 기반 추천
- **유사 아이템 검색**: 특정 아이템과 유사한 아이템 찾기
- **GPU 가속 지원**: CUDA 13.0 지원으로 빠른 추론

### 독서 모임 추천 시스템 (NEW! 📚)
- **개인 맞춤 추천**: 회원의 독서 히스토리와 평점 기반 추천
- **그룹 추천**: 여러 회원의 선호도를 종합한 모임용 책 추천
- **세 가지 집계 방법**: Average, Least Misery, Approval Voting
- **선호도 분석**: 회원의 독서 패턴과 선호 장르 자동 분석
- **평점 반영**: 1-5점 평점 데이터를 활용한 정확한 추천

### 인프라
- **FastAPI REST API**: 간단하고 빠른 API 인터페이스
- **자동 문서화**: Swagger UI를 통한 대화형 API 문서
- **GPU/CPU 자동 감지**: 사용 가능한 하드웨어에 따라 자동 선택
- **VS Code 통합**: 디버깅 및 개발 환경 완전 설정
- **Make 명령어**: 편리한 프로젝트 관리

## 🛠️ 프로젝트 구조

```
pytorch_example/
├── .vscode/                     # VS Code 설정
│   ├── settings.json           # 편집기 설정
│   ├── launch.json             # 디버그 설정
│   ├── tasks.json              # 태스크 설정
│   └── extensions.json         # 권장 확장 프로그램
├── app/
│   ├── __init__.py             # 패키지 초기화
│   ├── main.py                 # FastAPI 서버 메인
│   ├── model.py                # 이미지 분류 모델
│   ├── recommendation_model.py # VAE 추천 모델
│   └── book_club_recommender.py # 독서 모임 추천 시스템 (NEW!)
├── docs/
│   ├── API.md                  # API 문서
│   ├── PROJECT_STRUCTURE.md    # 프로젝트 구조 설명
│   ├── RECOMMENDATION_MODEL.md # 추천 모델 문서
│   └── BOOK_CLUB_RECOMMENDATION.md # 독서 모임 추천 문서 (NEW!)
├── saved_models/                # 학습된 모델 저장 디렉토리
├── .editorconfig               # 에디터 설정
├── .env.example                # 환경 변수 예시
├── .gitignore                  # Git 제외 파일
├── CONTRIBUTING.md             # 기여 가이드
├── Makefile                    # Make 명령어
├── pylintrc                    # Pylint 설정
├── README.md                   # 프로젝트 문서
├── requirements.txt            # 프로덕션 패키지
├── requirements-dev.txt        # 개발 패키지
├── run.sh                      # 서버 실행 스크립트
├── setup.sh                    # 환경 설정 스크립트
├── train_recommender.py        # 추천 모델 학습
├── train_book_club.py          # 독서 모임 모델 학습 (NEW!)
├── example_book_club_usage.py  # 독서 모임 사용 예제 (NEW!)
├── test_server.py              # 서버 테스트 스크립트
└── test_recommender_api.py     # 추천 API 테스트
```

자세한 구조 설명은 [PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)를 참고하세요.

## 🎯 추천 시스템 (Generative Recommendation Model)

이 프로젝트에는 VAE(Variational Autoencoder) 기반의 협업 필터링 추천 시스템이 포함되어 있습니다.

### 빠른 시작

```bash
# 1. 추천 모델 학습 (샘플 데이터 사용)
python train_recommender.py --epochs 50

# 2. 서버 실행 (추천 모델 포함)
./run.sh

# 3. 추천 API 테스트
python test_recommender_api.py
```

### 주요 API 엔드포인트

#### 1. 사용자 기반 추천
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_history": [10, 25, 37, 89, 123],
    "top_k": 10
  }'
```

#### 2. 유사 아이템 검색
```bash
curl -X POST http://localhost:8000/similar_items \
  -H "Content-Type: application/json" \
  -d '{
    "item_id": 42,
    "top_k": 5
  }'
```

자세한 내용은 [RECOMMENDATION_MODEL.md](docs/RECOMMENDATION_MODEL.md)를 참고하세요.

## 📚 독서 모임 추천 시스템

독서 모임에 특화된 추천 시스템으로, 회원들의 독서 히스토리와 평점을 기반으로 개인 및 그룹 추천을 제공합니다.

### 빠른 시작

```bash
# 1. 독서 모임 모델 학습
python train_book_club.py --epochs 20

# 2. 서버 실행
./run.sh

# 3. 사용 예제 실행
python example_book_club_usage.py
```

### 주요 API

#### 1. 개인 추천
```bash
curl -X POST http://localhost:8000/book_club/recommend_member \
  -H "Content-Type: application/json" \
  -d '{
    "member_id": 1,
    "reading_history": [10, 25, 37, 42, 58],
    "ratings": {"10": 5.0, "25": 4.0, "37": 4.5, "42": 3.0, "58": 5.0},
    "wishlist": [50, 78],
    "top_k": 10
  }'
```

#### 2. 그룹 추천 (세 가지 방법)
```bash
curl -X POST http://localhost:8000/book_club/recommend_group \
  -H "Content-Type: application/json" \
  -d '{
    "members_data": [
      {"member_id": 1, "reading_history": [10, 25], "ratings": {"10": 5.0, "25": 4.0}},
      {"member_id": 2, "reading_history": [15, 30], "ratings": {"15": 4.0, "30": 5.0}}
    ],
    "aggregation_method": "average",
    "top_k": 5
  }'
```

**집계 방법:**
- `average`: 평균 점수 (일반적인 경우)
- `least_misery`: 최소 만족도 (의견 차이가 큰 경우)
- `approval_voting`: 승인 투표 (인기도 중심)

자세한 내용은 [BOOK_CLUB_RECOMMENDATION.md](docs/BOOK_CLUB_RECOMMENDATION.md)를 참고하세요.

## 🚀 설치 및 실행

### 방법 1: Make 명령어 (권장)

```bash
# 1. 환경 설정
make setup

# 2. 서버 실행
make run
```

### 방법 2: 스크립트 실행

```bash
# 1. Python venv 패키지 설치
sudo apt update
sudo apt install python3.11-venv

# 2. 환경 설정
chmod +x setup.sh
./setup.sh

# 3. 서버 실행
chmod +x run.sh
./run.sh
```

### 방법 3: 수동 실행

```bash
# 1. 가상 환경 생성
python3 -m venv venv

# 2. 가상 환경 활성화
source venv/bin/activate

# 3. 패키지 설치
pip install -r requirements.txt

# 4. 서버 실행
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 방법 4: VS Code에서 실행

1. VS Code로 프로젝트 열기
2. 권장 확장 프로그램 설치 (자동 팝업)
3. **F5** 키를 눌러 디버그 모드로 서버 실행
4. 또는 **Ctrl+Shift+B**로 빌드 태스크 실행

서버가 시작되면 다음 주소로 접근할 수 있습니다:
- **API 서버**: http://localhost:8000
- **API 문서**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 📡 API 엔드포인트

상세한 API 문서는 [API.md](docs/API.md)를 참고하세요.

### 주요 엔드포인트

| 메소드 | 엔드포인트 | 설명 |
|--------|-----------|------|
| GET | `/` | 서버 정보 |
| GET | `/health` | 헬스 체크 |
| GET | `/model/info` | 모델 정보 |
| POST | `/predict` | 이미지 분류 |

### 빠른 예제

```bash
# 헬스 체크
curl http://localhost:8000/health

# 모델 정보
curl http://localhost:8000/model/info

# 이미지 분류
curl -X POST "http://localhost:8000/predict?top_k=5" \
  -F "file=@your_image.jpg"
```

## 🧪 테스트

테스트 스크립트를 사용하여 서버를 테스트할 수 있습니다:

```bash
# 기본 테스트 (헬스 체크, 모델 정보)
python test_server.py

# 이미지 예측 테스트
python test_server.py path/to/image.jpg
```

## 💻 개발 환경 (VS Code)

이 프로젝트는 완전한 VS Code 개발 환경을 제공합니다.

### 디버깅

- **F5**: FastAPI 서버를 디버그 모드로 실행
- 중단점 설정 가능
- 변수 검사 및 단계별 실행

### 태스크 (Ctrl+Shift+P → Tasks: Run Task)

- **Setup Environment**: 환경 설정
- **Run Server**: 서버 실행
- **Test Server**: 서버 테스트
- **Install Dependencies**: 패키지 설치
- **Format Code**: 코드 포맷팅
- **Lint Code**: 코드 린팅

### 권장 확장 프로그램

프로젝트를 열면 자동으로 설치를 권장합니다:
- Python
- Pylance
- Black Formatter
- Pylint
- 기타...

## 🔧 Make 명령어

```bash
make help          # 사용 가능한 명령어 보기
make setup         # 환경 설정
make install       # 프로덕션 패키지 설치
make install-dev   # 개발 패키지 설치
make run           # 서버 실행
make test          # 테스트 실행
make format        # 코드 포맷팅
make lint          # 코드 린팅
make profile       # GPU 프로파일링 (Nsight Systems)
make profile-quick # 빠른 프로파일링
make clean         # 캐시 정리
```

## 🔬 GPU 프로파일링

이 프로젝트는 NVIDIA Nsight Systems를 사용한 GPU 성능 분석을 지원합니다.

### 빠른 시작

```bash
# 인터랙티브 프로파일링 (권장)
make profile

# 또는
./run_profiling.sh

# 빠른 프로파일링 (코드만 실행)
make profile-quick
```

### 프로파일링 모드

1. **전체 프로파일링**: 이미지 분류 + 추천 시스템 (추론/학습) + Mixed Precision
2. **이미지 분류**: ResNet18 추론 성능
3. **추천 시스템 추론**: VAE 기반 추천 모델 추론
4. **추천 시스템 학습**: VAE 모델 학습 성능
5. **Mixed Precision**: FP16 학습 성능

### 생성되는 파일

```
profiling_results/
├── *.nsys-rep           # Nsight Systems 리포트 (GUI로 열기)
├── *.sqlite             # 프로파일링 데이터베이스
├── *_cuda_api.txt       # CUDA API 호출 통계
└── *_gpu_kernels.txt    # GPU 커널 실행 통계
```

### 결과 분석

```bash
# GUI로 보기 (로컬 머신에 Nsight Systems 설치 필요)
# .nsys-rep 파일을 다운로드하여 Nsight Systems GUI로 열기

# 통계 확인
cat profiling_results/*_cuda_api.txt
cat profiling_results/*_gpu_kernels.txt

# 추가 통계 생성
nsys stats profiling_results/*.nsys-rep --report cuda_api_sum
```

자세한 프로파일링 가이드는 [PROFILING_GUIDE.md](PROFILING_GUIDE.md)를 참고하세요.

## 🔧 커스터마이징

### 커스텀 모델 사용

`app/model.py`의 `ImageClassifier` 클래스를 수정하여 자신만의 모델을 사용할 수 있습니다:

```python
model = ImageClassifier(
    model_path="models/your_model.pth",
    num_classes=10  # 클래스 수
)
```

### 다른 모델 아키텍처 사용

ResNet18 대신 다른 모델을 사용하려면 `app/model.py`를 수정하세요:

```python
# ResNet50
self.model = models.resnet50(pretrained=True)

# EfficientNet
self.model = models.efficientnet_b0(pretrained=True)

# Vision Transformer
self.model = models.vit_b_16(pretrained=True)
```

## 📦 의존성 패키지

- **torch**: PyTorch 딥러닝 프레임워크
- **torchvision**: 컴퓨터 비전 모델과 변환
- **fastapi**: 현대적인 웹 프레임워크
- **uvicorn**: ASGI 서버
- **pillow**: 이미지 처리
- **numpy**: 수치 연산

## 💡 사용 예시

### Python에서 API 호출

```python
import requests

# 이미지 예측
with open("image.jpg", "rb") as f:
    files = {"file": ("image.jpg", f, "image/jpeg")}
    response = requests.post(
        "http://localhost:8000/predict",
        files=files,
        params={"top_k": 3}
    )
    result = response.json()
    print(result)
```

### cURL로 API 호출

```bash
# 헬스 체크
curl http://localhost:8000/health

# 이미지 예측
curl -X POST "http://localhost:8000/predict?top_k=5" \
  -F "file=@image.jpg"
```

## 🐛 트러블슈팅

### CUDA 관련 오류

GPU를 사용할 수 없는 경우, 자동으로 CPU를 사용합니다. CUDA 버전과 PyTorch 버전이 호환되는지 확인하세요.

### 메모리 부족

큰 모델이나 배치 크기를 사용할 때 메모리 부족 오류가 발생할 수 있습니다. 이 경우 더 작은 모델을 사용하거나 배치 크기를 줄이세요.

### 포트 충돌

8000 포트가 이미 사용 중이면 다른 포트를 사용하세요:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

## 📝 라이센스

MIT License

## 👤 작성자

PyTorch Example Project

## 🔗 참고 자료

- [PyTorch 공식 문서](https://pytorch.org/docs/)
- [FastAPI 공식 문서](https://fastapi.tiangolo.com/)
- [Torchvision Models](https://pytorch.org/vision/stable/models.html)


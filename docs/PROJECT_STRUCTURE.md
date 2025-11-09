# 프로젝트 구조

PyTorch Inference Server의 전체 프로젝트 구조를 설명합니다.

## 디렉토리 구조

```
pytorch_example/
├── .vscode/                    # VS Code 설정
│   ├── settings.json          # 편집기 설정
│   ├── launch.json            # 디버그 설정
│   ├── tasks.json             # 태스크 설정
│   └── extensions.json        # 권장 확장 프로그램
│
├── app/                        # 애플리케이션 코드
│   ├── __init__.py            # 패키지 초기화
│   ├── main.py                # FastAPI 서버 메인
│   └── model.py               # PyTorch 모델 클래스
│
├── docs/                       # 문서
│   ├── API.md                 # API 문서
│   └── PROJECT_STRUCTURE.md   # 프로젝트 구조 문서
│
├── models/                     # 모델 가중치 저장 디렉토리
│
├── venv/                       # Python 가상 환경 (git 제외)
│
├── .editorconfig              # 에디터 설정
├── .env.example               # 환경 변수 예시
├── .gitignore                 # Git 제외 파일
├── CONTRIBUTING.md            # 기여 가이드
├── Makefile                   # Make 명령어 정의
├── pylintrc                   # Pylint 설정
├── README.md                  # 프로젝트 소개
├── requirements.txt           # 프로덕션 패키지
├── requirements-dev.txt       # 개발 패키지
├── run.sh                     # 서버 실행 스크립트
├── setup.sh                   # 환경 설정 스크립트
└── test_server.py             # 서버 테스트 스크립트
```

## 주요 파일 설명

### 애플리케이션 코드 (app/)

#### `app/__init__.py`
- 패키지 초기화 파일
- 버전 정보 포함

#### `app/main.py`
- FastAPI 애플리케이션 메인 파일
- API 엔드포인트 정의
- 서버 시작/종료 이벤트 핸들러
- CORS 설정

**주요 엔드포인트:**
- `GET /`: 루트
- `GET /health`: 헬스 체크
- `GET /model/info`: 모델 정보
- `POST /predict`: 이미지 분류

#### `app/model.py`
- PyTorch 모델 래퍼 클래스
- 이미지 전처리 파이프라인
- 추론 로직

**주요 클래스:**
- `ImageClassifier`: 이미지 분류 모델 래퍼
- `SimpleModel`: 간단한 커스텀 모델 예제

### VS Code 설정 (.vscode/)

#### `settings.json`
- Python 인터프리터 설정
- 코드 포맷팅 설정 (Black)
- 린팅 설정 (Pylint)
- 편집기 설정

#### `launch.json`
- 디버깅 구성
- FastAPI 서버 디버그 모드
- 현재 파일 실행
- 테스트 스크립트 실행

#### `tasks.json`
- VS Code 태스크 정의
- 환경 설정
- 서버 실행
- 테스트 실행
- 패키지 설치
- 코드 포맷팅/린팅

#### `extensions.json`
- 권장 VS Code 확장 프로그램
- Python, Pylance, Black 등

### 스크립트 파일

#### `setup.sh`
- 환경 설정 스크립트
- 가상 환경 생성
- 패키지 설치
- 실행 권한: `chmod +x setup.sh`

#### `run.sh`
- 서버 실행 스크립트
- 가상 환경 활성화
- uvicorn으로 FastAPI 실행
- 실행 권한: `chmod +x run.sh`

#### `test_server.py`
- 서버 테스트 스크립트
- 헬스 체크 테스트
- 모델 정보 테스트
- 이미지 예측 테스트

### 설정 파일

#### `requirements.txt`
- 프로덕션 환경 패키지
- PyTorch, FastAPI, Uvicorn 등

#### `requirements-dev.txt`
- 개발 환경 패키지
- Black, Pylint, Pytest 등

#### `.gitignore`
- Git 버전 관리에서 제외할 파일
- 가상 환경, 캐시, 로그 등

#### `.env.example`
- 환경 변수 예시 파일
- 서버, 모델, API 설정

#### `.editorconfig`
- 에디터 설정 표준화
- 인덴트, 줄바꿈 등

#### `pylintrc`
- Pylint 린터 설정
- 코드 스타일 규칙

#### `Makefile`
- Make 명령어 정의
- 편리한 개발 워크플로우

### 문서 (docs/)

#### `API.md`
- REST API 상세 문서
- 엔드포인트 설명
- 요청/응답 예시

#### `PROJECT_STRUCTURE.md`
- 프로젝트 구조 설명 (이 파일)

### 기타

#### `README.md`
- 프로젝트 소개
- 빠른 시작 가이드
- 사용법

#### `CONTRIBUTING.md`
- 기여 가이드
- 개발 워크플로우
- 코딩 스타일

## 데이터 흐름

1. **클라이언트** → HTTP 요청 (이미지 업로드)
2. **FastAPI** → 요청 검증 및 처리
3. **ImageClassifier** → 이미지 전처리
4. **PyTorch Model** → 추론 수행
5. **FastAPI** → 결과 포맷팅
6. **클라이언트** ← JSON 응답 반환

```
Client
  ↓
FastAPI (main.py)
  ↓
ImageClassifier (model.py)
  ↓
ResNet18 (PyTorch)
  ↓
Prediction Results
  ↓
JSON Response
```

## 환경 구성

### 개발 환경

```bash
# 환경 설정
make setup

# 개발 패키지 설치
make install-dev

# 서버 실행 (리로드 모드)
make run
```

### 프로덕션 환경

```bash
# 환경 설정
./setup.sh

# 프로덕션 패키지만 설치
make install

# 서버 실행 (리로드 비활성화)
source venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 확장 가이드

### 새 엔드포인트 추가

`app/main.py`에 새 함수 추가:

```python
@app.post("/new-endpoint")
async def new_endpoint():
    return {"message": "New endpoint"}
```

### 새 모델 추가

`app/model.py`에 새 클래스 추가:

```python
class NewModel:
    def __init__(self):
        # 모델 초기화
        pass
    
    def predict(self, input_data):
        # 추론 로직
        pass
```

### 테스트 추가

`tests/` 디렉토리 생성 후 pytest 테스트 작성:

```python
# tests/test_api.py
def test_predict():
    # 테스트 코드
    pass
```

## 의존성 관리

### 새 패키지 추가

1. 가상 환경에서 설치:
```bash
venv/bin/pip install new-package
```

2. requirements.txt 업데이트:
```bash
venv/bin/pip freeze > requirements.txt
```

### 버전 고정

프로덕션 환경에서는 정확한 버전 명시:
```
torch==2.1.0
fastapi==0.104.1
```

개발 환경에서는 최소 버전 명시 가능:
```
torch>=2.1.0
fastapi>=0.104.0
```

## 배포

### Docker (향후 추가 예정)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app/ ./app/
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 시스템 서비스 (systemd)

```ini
[Unit]
Description=PyTorch Inference Server

[Service]
Type=simple
User=youruser
WorkingDirectory=/path/to/pytorch_example
ExecStart=/path/to/pytorch_example/venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

[Install]
WantedBy=multi-user.target
```

## 모니터링

### 로그 확인

```bash
# 서버 실행 시 stdout으로 로그 출력
./run.sh

# 또는 파일로 리다이렉트
./run.sh > logs/server.log 2>&1
```

### 성능 모니터링

- CPU/GPU 사용률 모니터링
- 요청 처리 시간 측정
- 메모리 사용량 추적

## 문제 해결

### 가상 환경 생성 실패

```bash
sudo apt install python3.11-venv
```

### 패키지 설치 오류

```bash
venv/bin/pip install --upgrade pip
make install
```

### CUDA 오류

PyTorch CPU 버전 사용:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## 참고 자료

- [FastAPI 공식 문서](https://fastapi.tiangolo.com/)
- [PyTorch 공식 문서](https://pytorch.org/docs/)
- [VS Code Python 가이드](https://code.visualstudio.com/docs/python/python-tutorial)


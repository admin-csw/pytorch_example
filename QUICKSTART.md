# 🚀 빠른 시작 가이드

PyTorch Inference Server를 5분 만에 실행하세요!

## ⚡ 초간단 시작 (3단계)

### 1️⃣ Python venv 설치
```bash
sudo apt update && sudo apt install python3.11-venv
```

### 2️⃣ 환경 설정 및 패키지 설치
```bash
make setup
```

### 3️⃣ 서버 실행
```bash
make run
```

✅ 완료! 브라우저에서 http://localhost:8000/docs 접속

## 📋 더 자세한 방법

### VS Code 사용자
1. 프로젝트를 VS Code로 열기
2. 권장 확장 프로그램 설치 (팝업 확인)
3. **F5** 누르기 → 서버 시작!

### 수동 설정
```bash
# 가상 환경 생성
python3 -m venv venv

# 가상 환경 활성화
source venv/bin/activate

# 패키지 설치
pip install -r requirements.txt

# 서버 실행
uvicorn app.main:app --reload
```

## 🧪 테스트하기

### 헬스 체크
```bash
curl http://localhost:8000/health
```

### 이미지 분류 (이미지 파일 필요)
```bash
curl -X POST "http://localhost:8000/predict?top_k=3" \
  -F "file=@your_image.jpg"
```

### Python 테스트 스크립트
```bash
python test_server.py
```

## 🎯 주요 URL

- **API 서버**: http://localhost:8000
- **대화형 문서**: http://localhost:8000/docs
- **API 문서**: http://localhost:8000/redoc

## 💡 유용한 명령어

```bash
make help          # 모든 명령어 보기
make test          # 서버 테스트
make format        # 코드 포맷팅
make clean         # 캐시 정리
```

## ❓ 문제 해결

### venv 생성 실패
```bash
sudo apt install python3.11-venv
```

### 포트 8000 이미 사용 중
```bash
# 다른 포트 사용
uvicorn app.main:app --port 8001
```

### GPU 사용하고 싶을 때
- CUDA가 설치되어 있으면 자동으로 GPU 사용
- `GET /health` 엔드포인트에서 device 확인 가능

## 📖 더 알아보기

- 전체 문서: [README.md](README.md)
- API 문서: [docs/API.md](docs/API.md)
- 프로젝트 구조: [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)
- 프로젝트 요약: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

---

즐거운 코딩 되세요! 🎉

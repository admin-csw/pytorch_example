# 기여 가이드

PyTorch Inference Server 프로젝트에 기여해 주셔서 감사합니다!

## 개발 환경 설정

1. **저장소 클론**
```bash
git clone git@github.com:admin-csw/pytorch_example.git
cd pytorch_example
```

2. **환경 설정**
```bash
# Python 3.11 필요
python3 --version

# 환경 설정
make setup
# 또는
./setup.sh
```

3. **개발 패키지 설치**
```bash
make install-dev
# 또는
venv/bin/pip install -r requirements-dev.txt
```

## 개발 워크플로우

### 코드 작성

1. **새 브랜치 생성**
```bash
git checkout -b feature/your-feature-name
```

2. **코드 작성 및 테스트**
```bash
# 서버 실행
make run

# 테스트
make test
```

3. **코드 포맷팅 및 린팅**
```bash
# 코드 포맷팅
make format

# 코드 린팅
make lint
```

### VS Code 활용

이 프로젝트는 VS Code 통합 설정이 포함되어 있습니다:

- **F5**: 디버그 모드로 서버 실행
- **Ctrl+Shift+B**: 기본 빌드 태스크 (서버 실행)
- **Ctrl+Shift+P** → "Tasks: Run Task": 다양한 태스크 실행

### 권장 확장 프로그램

프로젝트를 열면 자동으로 권장 확장 프로그램을 설치하라는 메시지가 표시됩니다:

- Python
- Pylance
- Black Formatter
- Pylint
- Jupyter
- AutoDocstring

## 코딩 스타일

- **포맷터**: Black (라인 길이 100)
- **린터**: Pylint
- **타입 체킹**: 기본 타입 체킹 활성화
- **Docstring**: Google 스타일

### 예시

```python
def predict_image(image_bytes: bytes, top_k: int = 5) -> dict:
    """
    이미지 분류 예측을 수행합니다.
    
    Args:
        image_bytes: 이미지 바이트 데이터
        top_k: 반환할 상위 예측 개수
        
    Returns:
        예측 결과 딕셔너리
        
    Raises:
        ValueError: 이미지가 유효하지 않은 경우
    """
    pass
```

## 커밋 메시지 규칙

커밋 메시지는 다음 형식을 따릅니다:

```
<타입>: <제목>

<본문>
```

**타입:**
- `feat`: 새로운 기능
- `fix`: 버그 수정
- `docs`: 문서 변경
- `style`: 코드 포맷팅
- `refactor`: 리팩토링
- `test`: 테스트 추가/수정
- `chore`: 빌드/설정 변경

**예시:**
```
feat: 배치 예측 API 추가

여러 이미지를 한 번에 예측할 수 있는 /batch-predict 엔드포인트를 추가했습니다.
```

## Pull Request

1. 변경 사항을 커밋하고 푸시합니다
```bash
git add .
git commit -m "feat: 새로운 기능 추가"
git push origin feature/your-feature-name
```

2. GitHub에서 Pull Request를 생성합니다

3. 코드 리뷰를 기다립니다

## 테스트

새로운 기능을 추가할 때는 반드시 테스트를 작성해 주세요.

```python
# test_api.py
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
```

## 문제 해결

문제가 발생하면 GitHub Issues에 등록해 주세요.

## 라이센스

이 프로젝트에 기여함으로써, 귀하의 기여가 프로젝트와 동일한 라이센스 하에 있음에 동의합니다.


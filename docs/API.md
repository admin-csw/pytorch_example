# API 문서

PyTorch Inference Server의 REST API 문서입니다.

## 기본 정보

- **Base URL**: `http://localhost:8000`
- **Content-Type**: `application/json` (파일 업로드 시 `multipart/form-data`)

## 인증

현재 버전은 인증이 필요하지 않습니다.

## 엔드포인트

### 1. 루트 엔드포인트

```
GET /
```

서버 정보와 사용 가능한 엔드포인트 목록을 반환합니다.

**응답:**
```json
{
  "message": "PyTorch Inference Server",
  "version": "1.0.0",
  "endpoints": {
    "health": "/health",
    "predict": "/predict",
    "docs": "/docs"
  }
}
```

---

### 2. 헬스 체크

```
GET /health
```

서버 상태를 확인합니다.

**응답:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda:0"
}
```

**상태 코드:**
- `200`: 정상
- `503`: 모델이 로드되지 않음

---

### 3. 모델 정보

```
GET /model/info
```

로드된 모델의 정보를 반환합니다.

**응답:**
```json
{
  "model_type": "ResNet18",
  "num_classes": 1000,
  "device": "cuda:0",
  "input_size": "224x224",
  "pretrained": true
}
```

**상태 코드:**
- `200`: 정상
- `503`: 모델이 로드되지 않음

---

### 4. 이미지 분류 예측

```
POST /predict
```

업로드된 이미지를 분류합니다.

**파라미터:**

| 이름 | 타입 | 필수 | 기본값 | 설명 |
|------|------|------|--------|------|
| file | File | Yes | - | 분류할 이미지 파일 |
| top_k | int | No | 5 | 반환할 상위 예측 개수 |

**요청 예시 (cURL):**
```bash
curl -X POST "http://localhost:8000/predict?top_k=3" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@cat.jpg"
```

**요청 예시 (Python):**
```python
import requests

with open("cat.jpg", "rb") as f:
    files = {"file": ("cat.jpg", f, "image/jpeg")}
    response = requests.post(
        "http://localhost:8000/predict",
        files=files,
        params={"top_k": 3}
    )
    result = response.json()
    print(result)
```

**성공 응답:**
```json
{
  "success": true,
  "predictions": [
    {
      "class_id": 281,
      "class_name": "class_281",
      "probability": 0.8234
    },
    {
      "class_id": 282,
      "class_name": "class_282",
      "probability": 0.1456
    },
    {
      "class_id": 285,
      "class_name": "class_285",
      "probability": 0.0234
    }
  ]
}
```

**에러 응답:**
```json
{
  "success": false,
  "error": "Invalid image format"
}
```

**상태 코드:**
- `200`: 성공
- `400`: 잘못된 요청 (파일 타입 오류 등)
- `500`: 서버 에러
- `503`: 모델이 로드되지 않음

**지원 이미지 형식:**
- JPEG (.jpg, .jpeg)
- PNG (.png)
- GIF (.gif)
- WebP (.webp)

---

## 에러 처리

모든 에러는 다음 형식으로 반환됩니다:

```json
{
  "detail": "에러 메시지"
}
```

### 일반적인 에러 코드

| 코드 | 설명 |
|------|------|
| 400 | Bad Request - 잘못된 요청 |
| 404 | Not Found - 존재하지 않는 엔드포인트 |
| 422 | Unprocessable Entity - 유효성 검사 실패 |
| 500 | Internal Server Error - 서버 내부 에러 |
| 503 | Service Unavailable - 서비스 사용 불가 |

---

## 제한 사항

- **최대 파일 크기**: 10MB
- **동시 요청**: 제한 없음 (서버 리소스에 따라 다름)
- **Rate Limiting**: 현재 버전에서는 없음

---

## 대화형 문서

FastAPI의 자동 생성 문서를 통해 API를 테스트할 수 있습니다:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 예제 시나리오

### 1. 기본 이미지 분류

```python
import requests

def classify_image(image_path: str, top_k: int = 5):
    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(
            "http://localhost:8000/predict",
            files=files,
            params={"top_k": top_k}
        )
    
    if response.status_code == 200:
        result = response.json()
        if result["success"]:
            for i, pred in enumerate(result["predictions"], 1):
                print(f"{i}. {pred['class_name']}: {pred['probability']:.4f}")
    else:
        print(f"Error: {response.status_code}")

classify_image("dog.jpg", top_k=3)
```

### 2. 배치 처리

```python
import requests
from pathlib import Path

def batch_classify(image_dir: str):
    results = {}
    
    for image_path in Path(image_dir).glob("*.jpg"):
        with open(image_path, "rb") as f:
            files = {"file": f}
            response = requests.post(
                "http://localhost:8000/predict",
                files=files,
                params={"top_k": 1}
            )
        
        if response.status_code == 200:
            result = response.json()
            if result["success"]:
                top_pred = result["predictions"][0]
                results[image_path.name] = top_pred["class_name"]
    
    return results

results = batch_classify("./images")
for filename, classification in results.items():
    print(f"{filename}: {classification}")
```

---

## 버전 히스토리

- **v1.0.0** (2024-11-09): 초기 릴리스
  - 이미지 분류 기능
  - ResNet18 모델 지원
  - 헬스 체크 엔드포인트


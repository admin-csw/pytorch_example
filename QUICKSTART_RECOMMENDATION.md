# 추천 시스템 빠른 시작 가이드

이 가이드는 Generative Recommendation Model을 5분 안에 실행하는 방법을 설명합니다.

## 📦 사전 요구사항

- Python 3.11+
- CUDA 가능한 GPU (선택사항, CPU도 가능)
- 가상환경 활성화

## 🚀 3단계로 시작하기

### 1단계: 추천 모델 학습 (2-3분)

```bash
# 가상환경 활성화
source venv/bin/activate

# 샘플 데이터로 모델 학습 (빠른 테스트용)
python train_recommender.py --num_users 500 --num_items 200 --epochs 10

# 더 나은 성능을 위한 전체 학습 (5-10분)
python train_recommender.py --epochs 50
```

**출력 예시:**
```
2025-11-09 01:09:02 - Training on cuda
2025-11-09 01:09:02 - Creating dataset...
2025-11-09 01:09:02 - Generating synthetic data: 500 users, 200 items
2025-11-09 01:09:02 - Data sparsity: 97.66%
Epoch 1/10 - Train Loss: 25.0621, Val Loss: 26.9103
...
Epoch 10/10 - Train Loss: 24.2500, Val Loss: 26.6827
2025-11-09 01:09:06 - Training completed!
✓ Saved model to saved_models/recommender_vae.pth
```

### 2단계: API 서버 실행

```bash
# 서버 시작
./run.sh

# 또는 직접 실행
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**서버가 정상 실행되면:**
```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Loading PyTorch model...
INFO:     Image classifier loaded successfully!
INFO:     Loading recommendation model...
INFO:     Recommender system loaded successfully!
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 3단계: 추천 테스트

**방법 A: 자동 테스트 스크립트 (권장)**

```bash
# 새 터미널에서
python test_recommender_api.py
```

**방법 B: curl 명령어**

```bash
# 사용자 기반 추천
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_history": [10, 25, 37, 89, 123],
    "top_k": 10
  }'

# 유사 아이템 검색
curl -X POST http://localhost:8000/similar_items \
  -H "Content-Type: application/json" \
  -d '{
    "item_id": 42,
    "top_k": 5
  }'
```

**방법 C: 웹 브라우저**

1. http://localhost:8000/docs 접속
2. "POST /recommend" 또는 "POST /similar_items" 클릭
3. "Try it out" 버튼 클릭
4. 요청 데이터 입력 후 "Execute"

## 📊 응답 예시

### 추천 API 응답

```json
{
  "success": true,
  "user_history_size": 5,
  "recommendations": [
    {
      "rank": 1,
      "item_id": 117,
      "score": 1.1068,
      "metadata": {
        "item_id": 117,
        "title": "Item_117",
        "category": "Category_7",
        "description": "Description for item 117"
      }
    },
    {
      "rank": 2,
      "item_id": 36,
      "score": 1.0922,
      "metadata": {
        "item_id": 36,
        "title": "Item_36",
        "category": "Category_6",
        "description": "Description for item 36"
      }
    }
    // ... 더 많은 추천
  ]
}
```

### 유사 아이템 API 응답

```json
{
  "success": true,
  "query_item_id": 42,
  "similar_items": [
    {
      "rank": 1,
      "item_id": 31,
      "similarity_score": 1.1953,
      "metadata": {
        "item_id": 31,
        "title": "Item_31",
        "category": "Category_1",
        "description": "Description for item 31"
      }
    }
    // ... 더 많은 유사 아이템
  ]
}
```

## 🔍 추가 기능

### 모델 정보 확인

```bash
curl http://localhost:8000/model/info
```

### 헬스 체크

```bash
curl http://localhost:8000/health
```

## 💡 커스터마이제이션

### 1. 아이템 메타데이터 변경

`app/recommendation_model.py`의 `_initialize_item_metadata` 메서드를 수정:

```python
def _initialize_item_metadata(self) -> Dict[int, Dict]:
    return {
        0: {
            "item_id": 0,
            "title": "맛있는 치킨",
            "category": "음식",
            "price": 18000,
            "image_url": "https://..."
        },
        # ...
    }
```

### 2. 실제 데이터로 학습

`train_recommender.py`를 수정하여 실제 사용자-아이템 상호작용 데이터 사용:

```python
import pandas as pd

# CSV 파일에서 데이터 로드
df = pd.read_csv('user_interactions.csv')
# user_id, item_id 컬럼 필요

# 사용자-아이템 행렬 생성
user_item_matrix = create_matrix_from_dataframe(df)
```

### 3. 하이퍼파라미터 튜닝

```bash
python train_recommender.py \
  --num_users 5000 \
  --num_items 1000 \
  --batch_size 128 \
  --epochs 100 \
  --lr 0.0005
```

## 🐛 문제 해결

### 문제: "Model not loaded" 오류
**해결:** 먼저 `train_recommender.py`를 실행하여 모델을 학습시키세요.

### 문제: GPU 메모리 부족
**해결:** `--batch_size`를 줄이거나 `--num_items`를 줄이세요.

### 문제: 추천 품질이 낮음
**해결:** 
- `--epochs` 증가 (50-100)
- 더 많은 사용자/아이템 데이터로 학습
- learning rate 조정 (`--lr 0.0005`)

## 📚 다음 단계

1. [RECOMMENDATION_MODEL.md](docs/RECOMMENDATION_MODEL.md) - 상세 문서
2. [API.md](docs/API.md) - 전체 API 문서
3. [CONTRIBUTING.md](CONTRIBUTING.md) - 기여 가이드

## 💬 질문이나 피드백

이슈를 열거나 프로젝트 저장소에 기여해주세요!

---

**즐거운 추천 시스템 구축 되세요! 🎉**


# Generative Recommendation Model

이 프로젝트에는 **VAE(Variational Autoencoder) 기반 협업 필터링 추천 시스템**이 포함되어 있습니다.

## 📋 목차

1. [모델 개요](#모델-개요)
2. [아키텍처](#아키텍처)
3. [학습 방법](#학습-방법)
4. [API 사용법](#api-사용법)
5. [예제](#예제)

## 모델 개요

### MultiVAE (Variational Autoencoder for Collaborative Filtering)

이 추천 모델은 다음 논문을 기반으로 합니다:
- **"Variational Autoencoders for Collaborative Filtering"** (Liang et al., 2018)

### 주요 특징

- **생성 모델**: VAE를 사용하여 사용자의 선호도를 잠재 공간(latent space)에서 모델링
- **비선형 관계**: 딥러닝을 통한 복잡한 사용자-아이템 관계 학습
- **확률적 추천**: 확률 분포를 학습하여 다양한 추천 제공
- **확장 가능**: GPU 가속을 통한 대규모 데이터 처리

## 아키텍처

```
사용자-아이템 상호작용 벡터 (num_items)
            ↓
    [Encoder Network]
    - Linear(num_items, 600) + Tanh
    - Linear(600, 200) + Tanh
            ↓
    [Latent Space]
    - μ (mean): Linear(200, 200)
    - log σ² (variance): Linear(200, 200)
    - Reparameterization: z = μ + σ * ε
            ↓
    [Decoder Network]
    - Linear(200, 200) + Tanh
    - Linear(200, 600) + Tanh
    - Linear(600, num_items)
            ↓
    아이템 점수 (num_items)
```

### 손실 함수

```
L = -E[log p(x|z)] + β * KL(q(z|x) || p(z))
```

- **재구성 손실**: 원본 상호작용 벡터를 얼마나 잘 복원하는지
- **KL Divergence**: 잠재 분포가 정규 분포에 얼마나 가까운지
- **β (annealing)**: KL 항의 가중치를 점진적으로 증가

## 학습 방법

### 1. 데이터 준비

```python
from train_recommender import SyntheticUserItemDataset

# 샘플 데이터 생성
dataset = SyntheticUserItemDataset(
    num_users=1000,
    num_items=500,
    sparsity=0.95  # 95% 희소성
)
```

### 2. 모델 학습

```bash
# 기본 설정으로 학습
python train_recommender.py

# 커스텀 설정
python train_recommender.py \
    --num_users 2000 \
    --num_items 1000 \
    --batch_size 128 \
    --epochs 100 \
    --lr 0.001 \
    --save_path saved_models/my_recommender.pth
```

### 3. 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| `num_users` | 1000 | 사용자 수 |
| `num_items` | 500 | 아이템 수 |
| `hidden_dims` | [600, 200] | 은닉층 차원 |
| `latent_dim` | 200 | 잠재 공간 차원 |
| `batch_size` | 64 | 배치 크기 |
| `num_epochs` | 50 | 학습 에포크 |
| `learning_rate` | 0.001 | 학습률 |
| `dropout` | 0.5 | 드롭아웃 비율 |

### 4. 학습 로그 예시

```
2025-11-09 01:00:00 - Creating dataset...
2025-11-09 01:00:01 - Data sparsity: 95.23%
2025-11-09 01:00:01 - Initializing model...
2025-11-09 01:00:02 - Training on cuda
2025-11-09 01:00:02 - Starting training...
Epoch 1/50 - Train Loss: 215.3421, Val Loss: 198.5432, KL Anneal: 0.10
Epoch 2/50 - Train Loss: 189.2341, Val Loss: 175.3421, KL Anneal: 0.20
...
Epoch 50/50 - Train Loss: 142.1234, Val Loss: 138.9876, KL Anneal: 1.00
2025-11-09 01:05:32 - Training completed!
```

## API 사용법

### 1. 서버 시작

```bash
# 모델을 학습한 후 서버 시작
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. 헬스 체크

```bash
curl http://localhost:8000/health
```

**응답:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "recommender_loaded": true,
  "device": "cuda"
}
```

### 3. 모델 정보 조회

```bash
curl http://localhost:8000/model/info
```

**응답:**
```json
{
  "image_classifier": {
    "model_type": "ResNet18",
    "num_classes": 1000,
    "device": "cuda",
    "input_size": "224x224",
    "pretrained": true
  },
  "recommender": {
    "model_type": "MultiVAE",
    "num_items": 500,
    "num_users": 1000,
    "device": "cuda",
    "latent_dim": 200
  }
}
```

### 4. 아이템 추천

**요청:**
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_history": [10, 25, 37, 89, 123, 156, 234, 267, 345, 412],
    "top_k": 10,
    "exclude_history": true
  }'
```

**응답:**
```json
{
  "success": true,
  "user_history_size": 10,
  "recommendations": [
    {
      "rank": 1,
      "item_id": 145,
      "score": 0.8732,
      "metadata": {
        "item_id": 145,
        "title": "Item_145",
        "category": "Category_5",
        "description": "Description for item 145"
      }
    },
    {
      "rank": 2,
      "item_id": 267,
      "score": 0.8421,
      "metadata": {
        "item_id": 267,
        "title": "Item_267",
        "category": "Category_7",
        "description": "Description for item 267"
      }
    }
    // ... 나머지 추천
  ]
}
```

### 5. 유사 아이템 찾기

**요청:**
```bash
curl -X POST http://localhost:8000/similar_items \
  -H "Content-Type: application/json" \
  -d '{
    "item_id": 42,
    "top_k": 5
  }'
```

**응답:**
```json
{
  "success": true,
  "query_item_id": 42,
  "similar_items": [
    {
      "rank": 1,
      "item_id": 143,
      "similarity_score": 0.9123,
      "metadata": {
        "item_id": 143,
        "title": "Item_143",
        "category": "Category_3",
        "description": "Description for item 143"
      }
    }
    // ... 나머지 유사 아이템
  ]
}
```

## 예제

### Python을 사용한 API 호출

```python
import requests
import json

BASE_URL = "http://localhost:8000"

# 1. 사용자 기반 추천
def get_recommendations(user_history, top_k=10):
    response = requests.post(
        f"{BASE_URL}/recommend",
        json={
            "user_history": user_history,
            "top_k": top_k,
            "exclude_history": True
        }
    )
    return response.json()

# 2. 유사 아이템 찾기
def get_similar_items(item_id, top_k=5):
    response = requests.post(
        f"{BASE_URL}/similar_items",
        json={
            "item_id": item_id,
            "top_k": top_k
        }
    )
    return response.json()

# 사용 예시
user_history = [10, 25, 37, 89, 123]
recommendations = get_recommendations(user_history)

print("추천 아이템:")
for rec in recommendations['recommendations']:
    print(f"  {rec['rank']}. {rec['metadata']['title']} (Score: {rec['score']:.4f})")

similar = get_similar_items(item_id=42)
print(f"\nItem 42와 유사한 아이템:")
for item in similar['similar_items']:
    print(f"  {item['rank']}. {item['metadata']['title']} "
          f"(Similarity: {item['similarity_score']:.4f})")
```

### JavaScript를 사용한 API 호출

```javascript
const BASE_URL = 'http://localhost:8000';

// 추천 받기
async function getRecommendations(userHistory, topK = 10) {
  const response = await fetch(`${BASE_URL}/recommend`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      user_history: userHistory,
      top_k: topK,
      exclude_history: true
    })
  });
  return await response.json();
}

// 사용 예시
const userHistory = [10, 25, 37, 89, 123];
getRecommendations(userHistory).then(data => {
  console.log('추천 아이템:', data.recommendations);
});
```

## 성능 최적화

### GPU 가속

모델은 자동으로 사용 가능한 GPU를 감지하고 사용합니다:

```python
# 모델 초기화 시 자동으로 GPU 감지
recommender = RecommenderSystem(
    num_items=500,
    device='cuda'  # 또는 'cpu'
)
```

### 배치 추론

여러 사용자에 대한 추천을 동시에 처리할 수 있습니다:

```python
# 배치 처리 (모델 내부에서 지원)
users_histories = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
]

recommendations = [
    recommender.recommend(history) 
    for history in users_histories
]
```

## 실제 환경 적용

### 1. 커스텀 데이터 사용

```python
from torch.utils.data import Dataset

class CustomUserItemDataset(Dataset):
    def __init__(self, user_item_matrix):
        # user_item_matrix: numpy array of shape (num_users, num_items)
        self.data = user_item_matrix
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.data[idx])
```

### 2. 아이템 메타데이터 커스터마이징

```python
# 데이터베이스나 파일에서 메타데이터 로드
recommender.item_metadata = {
    0: {
        "item_id": 0,
        "title": "실제 상품명",
        "category": "전자제품",
        "price": 29900,
        "image_url": "https://..."
    },
    # ...
}
```

### 3. 온라인 학습 (Incremental Learning)

```python
# 새로운 사용자 데이터로 모델 업데이트
optimizer = optim.Adam(recommender.model.parameters(), lr=1e-4)

for new_user_data in streaming_data:
    loss = recommender.train_step(new_user_data, optimizer)
    if loss < threshold:
        recommender.save_weights('updated_model.pth')
```

## 문제 해결

### Q: 모델이 로드되지 않습니다
**A:** 먼저 `train_recommender.py`를 실행하여 모델을 학습시켜야 합니다.

### Q: GPU 메모리 부족 오류
**A:** `batch_size`를 줄이거나 `hidden_dims`와 `latent_dim`을 작게 설정하세요.

### Q: 추천 품질이 낮습니다
**A:** 
- 더 많은 에포크로 학습
- 학습 데이터 증가
- 하이퍼파라미터 튜닝 (learning rate, hidden dims 등)

## 참고 문헌

1. Liang, D., Krishnan, R. G., Hoffman, M. D., & Jebara, T. (2018). 
   "Variational autoencoders for collaborative filtering." 
   In Proceedings of the 2018 World Wide Web Conference.

2. Kingma, D. P., & Welling, M. (2013). 
   "Auto-encoding variational bayes." 
   arXiv preprint arXiv:1312.6114.

## 라이선스

이 프로젝트는 MIT 라이선스를 따릅니다.


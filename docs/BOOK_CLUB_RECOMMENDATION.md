

# 독서 모임 추천 시스템

VAE(Variational Autoencoder) 기반의 독서 모임 특화 추천 시스템입니다.

## 📚 개요

이 시스템은 독서 모임의 특성을 반영하여 다음과 같은 기능을 제공합니다:

1. **개인 맞춤 추천**: 회원의 독서 히스토리와 평점을 기반으로 개인화된 책 추천
2. **그룹 추천**: 여러 회원의 선호도를 종합하여 다음 독서 모임에서 읽을 책 추천
3. **선호도 분석**: 회원의 독서 패턴과 선호 장르 분석
4. **평점 반영**: 1-5점 평점 데이터를 활용한 정확한 추천

## 🎯 주요 특징

### 1. 개별 회원 추천
- 읽은 책 히스토리 반영
- 평점 데이터 활용 (높은 평점 = 더 강한 선호도)
- 위시리스트 통합
- 선호 장르 자동 분석

### 2. 그룹 추천 (세 가지 방법)

#### Average (평균)
```
모든 회원의 예상 만족도 평균
→ 대부분의 회원이 만족할 책
```

#### Least Misery (최소 만족도)
```
가장 낮은 만족도를 기준으로 선택
→ 누구도 크게 싫어하지 않을 책
```

#### Approval Voting (승인 투표)
```
각 회원의 상위 추천에 포함된 횟수
→ 많은 회원이 좋아하는 책
```

## 🚀 빠른 시작

### 1. 모델 학습

```bash
# 가상환경 활성화
source venv/bin/activate

# 독서 모임 데이터로 학습
python train_book_club.py --num_members 100 --num_books 300 --epochs 20
```

### 2. 서버 시작

```bash
./run.sh
```

### 3. API 사용

#### 개별 회원 추천

```bash
curl -X POST http://localhost:8000/book_club/recommend_member \
  -H "Content-Type: application/json" \
  -d '{
    "member_id": 1,
    "reading_history": [10, 25, 37, 42, 58],
    "ratings": {
      "10": 5.0,
      "25": 4.0,
      "37": 4.5,
      "42": 3.0,
      "58": 5.0
    },
    "wishlist": [50, 78, 115],
    "top_k": 10
  }'
```

#### 그룹 추천

```bash
curl -X POST http://localhost:8000/book_club/recommend_group \
  -H "Content-Type: application/json" \
  -d '{
    "members_data": [
      {
        "member_id": 1,
        "reading_history": [10, 25, 37],
        "ratings": {"10": 5.0, "25": 4.0, "37": 4.5},
        "wishlist": [50]
      },
      {
        "member_id": 2,
        "reading_history": [15, 30, 45],
        "ratings": {"15": 4.0, "30": 5.0, "45": 3.5},
        "wishlist": [60]
      }
    ],
    "club_history": [10, 25],
    "top_k": 5,
    "aggregation_method": "average"
  }'
```

## 💡 사용 예제

### Python으로 API 호출

```python
import requests

BASE_URL = "http://localhost:8000"

# 개별 회원 추천
def get_personal_recommendations(member_id, reading_history, ratings):
    response = requests.post(
        f"{BASE_URL}/book_club/recommend_member",
        json={
            "member_id": member_id,
            "reading_history": reading_history,
            "ratings": ratings,
            "top_k": 10
        }
    )
    return response.json()

# 사용 예
recommendations = get_personal_recommendations(
    member_id=1,
    reading_history=[10, 25, 37, 42, 58],
    ratings={10: 5.0, 25: 4.0, 37: 4.5, 42: 3.0, 58: 5.0}
)

print("추천 책:")
for rec in recommendations['recommendations']:
    print(f"{rec['rank']}. {rec['title']} - {rec['author']}")
    print(f"   장르: {rec['genre']}, 점수: {rec['score']:.2f}")
```

### 그룹 추천

```python
def get_club_recommendations(members_data, aggregation_method="average"):
    response = requests.post(
        f"{BASE_URL}/book_club/recommend_group",
        json={
            "members_data": members_data,
            "top_k": 5,
            "aggregation_method": aggregation_method
        }
    )
    return response.json()

# 5명의 회원 데이터
members = [
    {
        "member_id": i,
        "reading_history": [...],  # 각 회원의 독서 히스토리
        "ratings": {...},          # 각 회원의 평점
        "wishlist": [...]          # 각 회원의 위시리스트
    }
    for i in range(1, 6)
]

# 세 가지 방법으로 추천
for method in ["average", "least_misery", "approval_voting"]:
    result = get_club_recommendations(members, method)
    print(f"\n집계 방법: {method}")
    for rec in result['recommendations']:
        print(f"  {rec['rank']}. {rec['title']}")
        print(f"     회원 만족도 - 평균: {rec['member_scores']['mean']:.2f}, "
              f"최소: {rec['member_scores']['min']:.2f}")
```

## 📊 응답 예시

### 개별 회원 추천 응답

```json
{
  "success": true,
  "member_id": 1,
  "reading_history_size": 5,
  "preferences": {
    "member_id": 1,
    "total_books_read": 5,
    "favorite_genres": [
      {"genre": "소설", "count": 2},
      {"genre": "에세이", "count": 2},
      {"genre": "시", "count": 1}
    ],
    "average_rating": 4.3,
    "genre_ratings": {
      "소설": {"mean": 4.75, "count": 2},
      "에세이": {"mean": 4.0, "count": 2}
    }
  },
  "recommendations": [
    {
      "rank": 1,
      "book_id": 145,
      "score": 3.857,
      "title": "책제목_145",
      "author": "한강",
      "genre": "소설",
      "published_year": 2021,
      "pages": 389,
      "description": "145번 책에 대한 설명입니다.",
      "isbn": "978-89-00145-5"
    }
    // ... 더 많은 추천
  ]
}
```

### 그룹 추천 응답

```json
{
  "success": true,
  "num_members": 5,
  "aggregation_method": "average",
  "club_history_size": 2,
  "recommendations": [
    {
      "rank": 1,
      "book_id": 271,
      "score": 2.349,
      "title": "책제목_271",
      "author": "이문열",
      "genre": "역사",
      "published_year": 2019,
      "pages": 412,
      "description": "271번 책에 대한 설명입니다.",
      "isbn": "978-89-00271-1",
      "member_scores": {
        "mean": 2.35,
        "min": -2.30,
        "max": 5.38,
        "std": 2.89
      }
    }
    // ... 더 많은 추천
  ]
}
```

## 🎓 실전 시나리오

### 시나리오 1: 새 회원의 첫 책 추천

```python
# 새 회원이 관심 있는 책만 선택
new_member = {
    "member_id": 99,
    "reading_history": [],  # 아직 읽은 책 없음
    "ratings": {},
    "wishlist": [10, 25, 50, 75, 100],  # 관심 있는 책들
    "top_k": 10
}

recommendations = get_personal_recommendations(**new_member)
# → 위시리스트와 유사한 책들 추천
```

### 시나리오 2: 다양한 취향의 모임

```python
# 다양한 독서 취향을 가진 5명의 회원
diverse_members = [
    {
        "member_id": 1,
        "reading_history": [...],  # 소설 선호
        "ratings": {...}
    },
    {
        "member_id": 2,
        "reading_history": [...],  # 에세이 선호
        "ratings": {...}
    },
    {
        "member_id": 3,
        "reading_history": [...],  # 역사 선호
        "ratings": {...}
    }
    # ...
]

# Least Misery 방법으로 모두가 수용할 수 있는 책 찾기
result = get_club_recommendations(diverse_members, "least_misery")
```

### 시나리오 3: 선호도 분석 활용

```python
# 회원의 독서 패턴 분석
response = requests.post(
    f"{BASE_URL}/book_club/recommend_member",
    json={
        "member_id": 1,
        "reading_history": [10, 25, 37, 42, 58, 91, 103],
        "ratings": {10: 5.0, 25: 4.0, 37: 4.5, 42: 3.0, 58: 5.0, 91: 4.0, 103: 3.5}
    }
)

result = response.json()
preferences = result['preferences']

print(f"회원의 선호 장르: {preferences['favorite_genres'][0]['genre']}")
print(f"평균 평점: {preferences['average_rating']:.2f}점")
# → 이 정보를 바탕으로 모임 운영 개선
```

## 🔧 커스터마이징

### 1. 책 메타데이터 변경

`app/book_club_recommender.py`의 `_initialize_book_metadata` 메서드를 수정:

```python
def _initialize_book_metadata(self):
    # 데이터베이스나 API에서 실제 책 정보 로드
    import pandas as pd
    
    books_df = pd.read_csv('books_database.csv')
    
    for _, row in books_df.iterrows():
        self.book_metadata[row['book_id']] = BookMetadata(
            book_id=row['book_id'],
            title=row['title'],
            author=row['author'],
            genre=row['genre'],
            published_year=row['year'],
            pages=row['pages'],
            description=row['description'],
            isbn=row['isbn'],
            cover_url=row['cover_url']
        )
```

### 2. 실제 독서 모임 데이터로 학습

```python
# train_book_club.py 수정

# CSV 파일에서 데이터 로드
import pandas as pd

# 회원-책 상호작용 데이터
# columns: member_id, book_id, rating, read_date
interactions_df = pd.read_csv('reading_history.csv')

# 회원-책 행렬 생성
user_item_matrix = interactions_df.pivot(
    index='member_id',
    columns='book_id',
    values='rating'
).fillna(0).values

# 이 행렬로 학습
dataset = CustomBookClubDataset(user_item_matrix)
```

### 3. 추가 기능 구현

```python
# 모임 히스토리 기반 추천
recommender.club_history = [10, 25, 42, 58, 91]

# 이 책들과 패턴이 비슷한 책 자동 추천
similar_books = recommender.get_books_similar_to_club_history(top_k=10)
```

## 📈 성능 최적화

### GPU 사용

```python
# 자동으로 GPU 감지 및 사용
recommender = BookClubRecommender(
    num_books=1000,
    device='cuda'  # 또는 'cpu'
)
```

### 대규모 데이터

```python
# 배치 크기 조정
python train_book_club.py \
    --num_members 10000 \
    --num_books 5000 \
    --batch_size 256 \
    --epochs 100
```

## ❓ FAQ

### Q: 새 회원에게는 어떻게 추천하나요?
**A:** 위시리스트를 활용하거나, 모임의 인기 책을 추천합니다. 데이터가 쌓이면 정확도가 향상됩니다.

### Q: 그룹 추천 시 어떤 방법을 선택해야 하나요?
**A:** 
- **Average**: 일반적인 경우, 균형잡힌 추천
- **Least Misery**: 의견 차이가 큰 경우, 모두가 수용할 책
- **Approval Voting**: 인기도 중심, 활발한 토론 원할 때

### Q: 평점이 없는 데이터도 사용할 수 있나요?
**A:** 네, 평점 없이 읽은/안 읽은 데이터만으로도 학습 가능합니다.

### Q: 실시간으로 추천이 업데이트되나요?
**A:** 현재는 모델 재학습이 필요합니다. 온라인 학습 기능은 추후 추가 예정입니다.

## 📚 추가 자료

- [RECOMMENDATION_MODEL.md](RECOMMENDATION_MODEL.md) - VAE 모델 상세 설명
- [API.md](API.md) - 전체 API 문서
- [example_book_club_usage.py](../example_book_club_usage.py) - 실행 가능한 예제

## 🤝 기여

프로젝트 개선에 기여하고 싶다면 [CONTRIBUTING.md](../CONTRIBUTING.md)를 참고하세요.

---

**즐거운 독서 모임 되세요! 📖✨**


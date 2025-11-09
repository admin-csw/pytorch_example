"""
독서 모임을 위한 VAE 기반 추천 시스템
회원들의 독서 히스토리, 위시리스트, 평점을 종합하여 그룹 추천 제공
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from collections import defaultdict

from app.recommendation_model import MultiVAE, RecommenderSystem

logger = logging.getLogger(__name__)


@dataclass
class BookMetadata:
    """책 메타데이터"""
    book_id: int
    title: str
    author: str
    genre: str
    published_year: int
    pages: int
    description: str
    isbn: Optional[str] = None
    cover_url: Optional[str] = None


@dataclass
class Member:
    """독서 모임 회원 정보"""
    member_id: int
    name: str
    joined_date: str


@dataclass
class BookRating:
    """책 평점 정보"""
    member_id: int
    book_id: int
    rating: float  # 1-5점
    read_date: Optional[str] = None
    review: Optional[str] = None


class BookClubRecommender:
    """
    독서 모임을 위한 추천 시스템

    기능:
    1. 회원들의 독서 히스토리 기반 개인 추천
    2. 그룹 전체의 선호도를 고려한 다음 독서 모임 책 추천
    3. 평점 데이터를 활용한 정확도 향상
    4. 위시리스트 통합
    """

    def __init__(
        self,
        num_books: int,
        num_members: int = 100,
        hidden_dims: List[int] = [600, 200],
        latent_dim: int = 200,
        dropout: float = 0.5,
        device: str = None
    ):
        """
        Args:
            num_books: 전체 책 수
            num_members: 전체 회원 수
            hidden_dims: 은닉층 차원
            latent_dim: 잠재 공간 차원
            dropout: 드롭아웃 비율
            device: 디바이스 ('cuda' 또는 'cpu')
        """
        self.num_books = num_books
        self.num_members = num_members

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Initializing BookClubRecommender on {self.device}")

        # VAE 모델 초기화
        self.model = MultiVAE(
            num_items=num_books,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout
        ).to(self.device)

        # 책 메타데이터 (실제로는 DB나 파일에서 로드)
        self.book_metadata: Dict[int, BookMetadata] = {}
        self._initialize_book_metadata()

        # 회원 정보
        self.members: Dict[int, Member] = {}

        # 독서 모임 히스토리 (모임에서 함께 읽은 책들)
        self.club_history: List[int] = []

        # 평가 모드로 설정
        self.model.eval()

    def _initialize_book_metadata(self):
        """책 메타데이터 초기화 (샘플 데이터)"""
        # 실제 환경에서는 데이터베이스나 API에서 로드
        genres = ["소설", "시", "에세이", "자기계발", "과학", "역사", "철학", "경제"]
        authors = ["김영하", "한강", "정유정", "박완서", "황석영", "조남주", "김훈", "이문열"]

        for i in range(self.num_books):
            self.book_metadata[i] = BookMetadata(
                book_id=i,
                title=f"책제목_{i}",
                author=authors[i % len(authors)],
                genre=genres[i % len(genres)],
                published_year=2000 + (i % 24),
                pages=200 + (i * 13) % 400,
                description=f"{i}번 책에 대한 설명입니다.",
                isbn=f"978-89-{i:05d}-{i%10}"
            )

    def add_member(self, member_id: int, name: str, joined_date: str):
        """회원 추가"""
        self.members[member_id] = Member(
            member_id=member_id,
            name=name,
            joined_date=joined_date
        )
        logger.info(f"Added member: {name} (ID: {member_id})")

    def set_club_history(self, book_ids: List[int]):
        """독서 모임 히스토리 설정"""
        self.club_history = book_ids
        logger.info(f"Set club history: {len(book_ids)} books")

    def load_weights(self, model_path: str):
        """사전 학습된 모델 로드"""
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            logger.info(f"Loaded model weights from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load weights: {str(e)}")
            raise

    def save_weights(self, model_path: str):
        """모델 가중치 저장"""
        try:
            torch.save(self.model.state_dict(), model_path)
            logger.info(f"Saved model weights to {model_path}")
        except Exception as e:
            logger.error(f"Failed to save weights: {str(e)}")
            raise

    @torch.no_grad()
    def recommend_for_member(
        self,
        member_id: int,
        reading_history: List[int],
        ratings: Dict[int, float] = None,
        wishlist: List[int] = None,
        top_k: int = 10,
        exclude_history: bool = True
    ) -> List[Dict]:
        """
        개별 회원을 위한 책 추천

        Args:
            member_id: 회원 ID
            reading_history: 읽은 책 ID 리스트
            ratings: 책 평점 딕셔너리 {book_id: rating}
            wishlist: 읽고 싶은 책 ID 리스트
            top_k: 추천할 책 수
            exclude_history: 이미 읽은 책 제외 여부

        Returns:
            추천 책 리스트
        """
        self.model.eval()

        # 회원-책 상호작용 벡터 생성
        member_vector = torch.zeros(self.num_books, device=self.device)

        # 읽은 책에 가중치 부여 (평점이 있으면 평점 사용, 없으면 1.0)
        for book_id in reading_history:
            if 0 <= book_id < self.num_books:
                if ratings and book_id in ratings:
                    # 평점을 0-1 사이로 정규화 (1-5점 -> 0.2-1.0)
                    member_vector[book_id] = ratings[book_id] / 5.0
                else:
                    member_vector[book_id] = 1.0

        # 위시리스트 책에 낮은 가중치 부여 (관심 표시)
        if wishlist:
            for book_id in wishlist:
                if 0 <= book_id < self.num_books and member_vector[book_id] == 0:
                    member_vector[book_id] = 0.3

        if member_vector.sum() == 0:
            logger.warning(f"No valid books for member {member_id}")
            # 인기 책 추천
            recommendations = self._get_popular_books(top_k)
        else:
            member_vector = member_vector.unsqueeze(0)  # (1, num_books)

            # 모델 추론
            recon_x, _, _ = self.model(member_vector)
            scores = recon_x[0].cpu().numpy()

            # 이미 읽은 책 제외
            if exclude_history:
                for book_id in reading_history:
                    if 0 <= book_id < self.num_books:
                        scores[book_id] = -np.inf

            # Top-K 추출
            top_indices = np.argsort(scores)[::-1][:top_k]
            recommendations = top_indices.tolist()

        # 메타데이터와 함께 결과 반환
        results = []
        for rank, book_id in enumerate(recommendations, 1):
            book_id = int(book_id)  # numpy.int64 -> int 변환
            book_info = self.book_metadata.get(book_id)
            if book_info:
                results.append({
                    "rank": int(rank),
                    "book_id": book_id,
                    "score": float(scores[book_id]) if 'scores' in locals() else 0.0,
                    "title": book_info.title,
                    "author": book_info.author,
                    "genre": book_info.genre,
                    "published_year": int(book_info.published_year),
                    "pages": int(book_info.pages),
                    "description": book_info.description,
                    "isbn": book_info.isbn
                })

        return results

    @torch.no_grad()
    def recommend_for_club(
        self,
        members_data: List[Dict],
        club_history: List[int] = None,
        top_k: int = 10,
        aggregation_method: str = "average"
    ) -> List[Dict]:
        """
        독서 모임 전체를 위한 책 추천 (그룹 추천)

        Args:
            members_data: 회원들의 데이터 리스트
                [{
                    "member_id": int,
                    "reading_history": List[int],
                    "ratings": Dict[int, float],
                    "wishlist": List[int]
                }, ...]
            club_history: 모임에서 함께 읽은 책들
            top_k: 추천할 책 수
            aggregation_method: 집계 방법
                - "average": 평균 점수
                - "least_misery": 최소 만족도 (가장 낮은 점수 기준)
                - "approval_voting": 승인 투표 (상위 N개에 포함된 횟수)

        Returns:
            그룹 추천 책 리스트
        """
        self.model.eval()

        if not members_data:
            logger.warning("No member data provided")
            return []

        # 각 회원의 선호도 점수 수집
        all_scores = []

        for member_data in members_data:
            member_vector = torch.zeros(self.num_books, device=self.device)

            reading_history = member_data.get("reading_history", [])
            ratings = member_data.get("ratings", {})
            wishlist = member_data.get("wishlist", [])

            # 읽은 책 가중치
            for book_id in reading_history:
                if 0 <= book_id < self.num_books:
                    if ratings and book_id in ratings:
                        member_vector[book_id] = ratings[book_id] / 5.0
                    else:
                        member_vector[book_id] = 1.0

            # 위시리스트 가중치
            for book_id in wishlist:
                if 0 <= book_id < self.num_books and member_vector[book_id] == 0:
                    member_vector[book_id] = 0.3

            if member_vector.sum() > 0:
                member_vector = member_vector.unsqueeze(0)
                recon_x, _, _ = self.model(member_vector)
                scores = recon_x[0].cpu().numpy()
                all_scores.append(scores)

        if not all_scores:
            logger.warning("No valid member scores")
            return self._get_popular_books(top_k)

        # 점수 집계
        all_scores = np.array(all_scores)  # (num_members, num_books)

        if aggregation_method == "average":
            # 평균 점수
            aggregated_scores = np.mean(all_scores, axis=0)
        elif aggregation_method == "least_misery":
            # 최소 점수 (모든 회원이 어느정도 만족하는 책)
            aggregated_scores = np.min(all_scores, axis=0)
        elif aggregation_method == "approval_voting":
            # 각 회원의 상위 20%에 포함되는 횟수
            threshold_percentile = 80
            approval_votes = np.zeros(self.num_books)
            for scores in all_scores:
                threshold = np.percentile(scores, threshold_percentile)
                approval_votes += (scores >= threshold).astype(float)
            aggregated_scores = approval_votes
        else:
            aggregated_scores = np.mean(all_scores, axis=0)

        # 모임 히스토리에 있는 책 제외
        if club_history is None:
            club_history = self.club_history

        for book_id in club_history:
            if 0 <= book_id < self.num_books:
                aggregated_scores[book_id] = -np.inf

        # 모든 회원이 이미 읽은 책 제외
        for member_data in members_data:
            for book_id in member_data.get("reading_history", []):
                if 0 <= book_id < self.num_books:
                    # 과반수 이상이 읽었으면 제외
                    pass

        # Top-K 추출
        top_indices = np.argsort(aggregated_scores)[::-1][:top_k]

        # 결과 생성
        results = []
        for rank, book_id in enumerate(top_indices, 1):
            book_info = self.book_metadata.get(int(book_id))  # numpy.int64 -> int
            if book_info:
                # 각 회원별 예상 만족도 계산
                member_individual_scores = {}
                for member_idx, member_data in enumerate(members_data):
                    member_id = member_data.get("member_id", member_idx + 1)
                    score = float(all_scores[member_idx][book_id])  # numpy.float -> float
                    member_individual_scores[str(member_id)] = score  # 키를 문자열로

                results.append({
                    "rank": int(rank),
                    "book_id": int(book_id),  # numpy.int64 -> int
                    "group_score": float(aggregated_scores[book_id]),  # 웹 UI가 기대하는 필드명
                    "title": book_info.title,
                    "author": book_info.author,
                    "genre": book_info.genre,
                    "published_year": int(book_info.published_year),
                    "pages": int(book_info.pages),
                    "description": book_info.description,
                    "isbn": book_info.isbn,
                    "member_scores": member_individual_scores  # 각 회원의 개별 점수
                })

        return results

    def _get_popular_books(self, top_k: int) -> List[int]:
        """인기 책 추천 (폴백)"""
        # 실제로는 전체 평점 평균이나 읽은 횟수로 결정
        return list(range(min(top_k, self.num_books)))

    def analyze_member_preferences(
        self,
        member_id: int,
        reading_history: List[int],
        ratings: Dict[int, float] = None
    ) -> Dict:
        """
        회원의 독서 선호도 분석

        Returns:
            선호 장르, 평균 평점, 독서 패턴 등
        """
        if not reading_history:
            return {"error": "No reading history"}

        # 장르별 통계
        genre_counts = defaultdict(int)
        genre_ratings = defaultdict(list)

        for book_id in reading_history:
            if book_id in self.book_metadata:
                book = self.book_metadata[book_id]
                genre_counts[book.genre] += 1

                if ratings and book_id in ratings:
                    genre_ratings[book.genre].append(ratings[book_id])

        # 선호 장르 (가장 많이 읽은 장르)
        favorite_genres = sorted(
            genre_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]

        # 평균 평점
        avg_rating = None
        if ratings:
            all_ratings = [r for r in ratings.values() if r > 0]
            if all_ratings:
                avg_rating = np.mean(all_ratings)

        return {
            "member_id": member_id,
            "total_books_read": len(reading_history),
            "favorite_genres": [
                {"genre": genre, "count": count}
                for genre, count in favorite_genres
            ],
            "average_rating": float(avg_rating) if avg_rating else None,
            "genre_ratings": {
                genre: {
                    "mean": float(np.mean(ratings)),
                    "count": len(ratings)
                }
                for genre, ratings in genre_ratings.items()
                if ratings
            }
        }

    def get_book_info(self, book_id: int) -> Optional[Dict]:
        """책 정보 조회"""
        book = self.book_metadata.get(book_id)
        if book:
            return {
                "book_id": int(book.book_id),
                "title": book.title,
                "author": book.author,
                "genre": book.genre,
                "published_year": int(book.published_year),
                "pages": int(book.pages),
                "description": book.description,
                "isbn": book.isbn,
                "cover_url": book.cover_url
            }
        return None


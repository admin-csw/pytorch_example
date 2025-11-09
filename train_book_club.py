"""
독서 모임 추천 시스템 학습 스크립트
실제 독서 모임 데이터 패턴을 반영한 학습
"""
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import json

from app.book_club_recommender import BookClubRecommender
from app.recommendation_model import vae_loss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BookClubDataset(Dataset):
    """독서 모임 데이터셋"""

    def __init__(
        self,
        num_members: int = 100,
        num_books: int = 500,
        sparsity: float = 0.97,
        include_ratings: bool = True
    ):
        """
        Args:
            num_members: 회원 수
            num_books: 책 수
            sparsity: 희소성 (독서 데이터는 매우 희소함)
            include_ratings: 평점 포함 여부
        """
        self.num_members = num_members
        self.num_books = num_books
        self.include_ratings = include_ratings

        logger.info(f"Generating book club data: {num_members} members, {num_books} books")

        # 독서 모임 특성을 반영한 데이터 생성
        self.data, self.ratings, self.member_info = self._generate_book_club_data(
            num_members, num_books, sparsity
        )

        logger.info(f"Data sparsity: {np.sum(self.data == 0) / self.data.size:.2%}")
        logger.info(f"Average books per member: {np.sum(self.data > 0, axis=1).mean():.1f}")

    def _generate_book_club_data(
        self,
        num_members: int,
        num_books: int,
        sparsity: float
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        독서 모임 특성을 반영한 데이터 생성

        특징:
        - 장르 기반 클러스터링
        - 독서 모임에서 함께 읽은 책 (높은 상관관계)
        - 개인의 독서 취향
        - 평점 분포 (1-5점)
        """

        # 장르 정의
        genres = ["소설", "시", "에세이", "자기계발", "과학", "역사", "철학", "경제"]
        book_genres = np.random.choice(len(genres), num_books)

        # 회원을 독서 취향 그룹으로 분류
        num_taste_groups = 5
        member_taste_groups = np.random.randint(0, num_taste_groups, num_members)

        # 취향 그룹별 장르 선호도
        taste_genre_affinity = np.random.rand(num_taste_groups, len(genres))
        taste_genre_affinity = taste_genre_affinity / taste_genre_affinity.sum(axis=1, keepdims=True)

        # 회원-책 상호작용 행렬
        data = np.zeros((num_members, num_books))
        ratings = np.zeros((num_members, num_books))

        # 독서 모임에서 함께 읽은 책들 (전체 회원의 30-50%가 읽음)
        num_club_books = int(num_books * 0.05)  # 전체 책의 5%
        club_books = np.random.choice(num_books, num_club_books, replace=False)

        member_info = []

        for member_id in range(num_members):
            taste_group = member_taste_groups[member_id]

            # 이 회원이 읽을 책 수 (power law 분포)
            # 독서광부터 초보까지 다양
            num_books_to_read = int(np.random.pareto(1.5) * 10 + 5)
            num_books_to_read = min(num_books_to_read, int(num_books * (1 - sparsity)))

            # 모임 책 참여율 (50% 정도는 모임 책을 읽음)
            if np.random.random() < 0.7:
                # 모임에 활발히 참여하는 회원
                participation_rate = np.random.uniform(0.5, 1.0)
                num_club_books_read = int(len(club_books) * participation_rate)
                club_books_read = np.random.choice(
                    club_books,
                    num_club_books_read,
                    replace=False
                )

                for book_id in club_books_read:
                    data[member_id, book_id] = 1.0
                    # 모임 책은 비교적 고른 평점 분포
                    ratings[member_id, book_id] = np.random.choice([3, 4, 5], p=[0.3, 0.5, 0.2])

                remaining_books = num_books_to_read - num_club_books_read
            else:
                # 모임에 덜 참여하는 회원
                remaining_books = num_books_to_read

            if remaining_books > 0:
                # 개인 취향에 맞는 책 선택
                # 장르 선호도에 따른 확률 계산
                book_probs = np.array([
                    taste_genre_affinity[taste_group, book_genres[i]]
                    for i in range(num_books)
                ])

                # 이미 읽은 책 제외
                available_books = np.where(data[member_id] == 0)[0]
                if len(available_books) > 0:
                    book_probs_available = book_probs[available_books]
                    book_probs_available = book_probs_available / book_probs_available.sum()

                    books_to_select = min(remaining_books, len(available_books))
                    selected_books = np.random.choice(
                        available_books,
                        books_to_select,
                        replace=False,
                        p=book_probs_available
                    )

                    for book_id in selected_books:
                        data[member_id, book_id] = 1.0
                        # 개인이 선택한 책은 높은 평점 경향
                        ratings[member_id, book_id] = np.random.choice(
                            [3, 4, 5],
                            p=[0.1, 0.4, 0.5]
                        )

            # 회원 정보 저장
            books_read = np.where(data[member_id] > 0)[0].tolist()
            member_ratings = {
                int(book_id): float(ratings[member_id, book_id])
                for book_id in books_read
            }

            member_info.append({
                "member_id": member_id,
                "name": f"회원_{member_id}",
                "taste_group": int(taste_group),
                "reading_history": books_read,
                "ratings": member_ratings,
                "total_books": len(books_read)
            })

        return data, ratings, member_info

    def __len__(self) -> int:
        return self.num_members

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.include_ratings:
            # 평점을 반영한 가중치 사용
            weighted_data = self.data[idx] * (self.ratings[idx] / 5.0)
            return torch.FloatTensor(weighted_data)
        else:
            return torch.FloatTensor(self.data[idx])

    def get_member_info(self, idx: int) -> Dict:
        """회원 정보 반환"""
        return self.member_info[idx]

    def save_sample_data(self, filepath: str):
        """샘플 데이터 저장 (테스트용)"""
        sample_data = {
            "num_members": self.num_members,
            "num_books": self.num_books,
            "members": self.member_info[:10],  # 처음 10명만
            "sparsity": float(np.sum(self.data == 0) / self.data.size)
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved sample data to {filepath}")


def train_book_club_recommender(
    num_members: int = 100,
    num_books: int = 500,
    hidden_dims: list = [600, 200],
    latent_dim: int = 200,
    batch_size: int = 32,
    num_epochs: int = 50,
    learning_rate: float = 1e-3,
    save_path: str = "saved_models/book_club_recommender.pth"
):
    """
    독서 모임 추천 시스템 학습
    """
    # 디바이스 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on {device}")

    # 데이터셋 생성
    logger.info("Creating book club dataset...")
    dataset = BookClubDataset(
        num_members=num_members,
        num_books=num_books,
        sparsity=0.97,  # 독서 데이터는 매우 희소
        include_ratings=True
    )

    # 샘플 데이터 저장
    dataset.save_sample_data("data/book_club_sample.json")

    # 학습/검증 데이터 분할
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    # 모델 초기화
    logger.info("Initializing BookClubRecommender...")
    recommender = BookClubRecommender(
        num_books=num_books,
        num_members=num_members,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        dropout=0.5,
        device=device
    )

    # 옵티마이저
    optimizer = optim.Adam(recommender.model.parameters(), lr=learning_rate)

    # KL annealing 스케줄러
    total_anneal_steps = 10
    anneal = 0.0

    # 학습 루프
    logger.info("Starting training...")
    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        # KL annealing
        if epoch < total_anneal_steps:
            anneal = (epoch + 1) / total_anneal_steps
        else:
            anneal = 1.0

        # 학습
        recommender.model.train()
        train_loss = 0.0

        for batch_data in train_loader:
            batch_data = batch_data.to(device)
            optimizer.zero_grad()

            recon_batch, mu, logvar = recommender.model(batch_data)
            loss = vae_loss(recon_batch, batch_data, mu, logvar, anneal)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # 검증
        recommender.model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_data in val_loader:
                batch_data = batch_data.to(device)
                recon_batch, mu, logvar = recommender.model(batch_data)
                loss = vae_loss(recon_batch, batch_data, mu, logvar, anneal)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        logger.info(
            f"Epoch {epoch+1}/{num_epochs} - "
            f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
            f"KL Anneal: {anneal:.2f}"
        )

        # 최고 성능 모델 저장
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            recommender.save_weights(save_path)
            logger.info(f"Saved best model with val_loss: {val_loss:.4f}")

    logger.info("Training completed!")
    return recommender, dataset


def test_book_club_recommendations(
    recommender: BookClubRecommender,
    dataset: BookClubDataset
):
    """독서 모임 추천 테스트"""
    logger.info("\n" + "="*70)
    logger.info("독서 모임 추천 시스템 테스트")
    logger.info("="*70)

    # 테스트 회원 선택
    test_members = [dataset.get_member_info(i) for i in range(5)]

    # 1. 개별 회원 추천
    logger.info("\n【1】 개별 회원 추천 테스트")
    logger.info("-" * 70)

    test_member = test_members[0]
    logger.info(f"\n회원: {test_member['name']}")
    logger.info(f"읽은 책: {len(test_member['reading_history'])}권")

    recommendations = recommender.recommend_for_member(
        member_id=test_member['member_id'],
        reading_history=test_member['reading_history'],
        ratings=test_member['ratings'],
        top_k=5
    )

    logger.info("\n추천 책:")
    for rec in recommendations:
        logger.info(
            f"  {rec['rank']}. {rec['title']} - {rec['author']} "
            f"(장르: {rec['genre']}, 점수: {rec['score']:.3f})"
        )

    # 2. 그룹 추천 (독서 모임용)
    logger.info("\n【2】 독서 모임 그룹 추천 테스트")
    logger.info("-" * 70)

    logger.info(f"\n참여 회원: {len(test_members)}명")
    for member in test_members:
        logger.info(f"  - {member['name']}: {len(member['reading_history'])}권 읽음")

    # 세 가지 집계 방법 비교
    for method in ["average", "least_misery", "approval_voting"]:
        logger.info(f"\n집계 방법: {method}")

        members_data = [
            {
                "member_id": m['member_id'],
                "reading_history": m['reading_history'],
                "ratings": m['ratings'],
                "wishlist": []
            }
            for m in test_members
        ]

        group_recs = recommender.recommend_for_club(
            members_data=members_data,
            club_history=[],
            top_k=3,
            aggregation_method=method
        )

        for rec in group_recs:
            logger.info(
                f"  {rec['rank']}. {rec['title']} - {rec['author']} "
                f"(점수: {rec['score']:.3f})"
            )
            logger.info(
                f"      회원 만족도 - "
                f"평균: {rec['member_scores']['mean']:.2f}, "
                f"최소: {rec['member_scores']['min']:.2f}, "
                f"최대: {rec['member_scores']['max']:.2f}"
            )

    # 3. 회원 선호도 분석
    logger.info("\n【3】 회원 선호도 분석")
    logger.info("-" * 70)

    analysis = recommender.analyze_member_preferences(
        member_id=test_member['member_id'],
        reading_history=test_member['reading_history'],
        ratings=test_member['ratings']
    )

    logger.info(f"\n회원: {test_member['name']}")
    logger.info(f"총 독서량: {analysis['total_books_read']}권")
    logger.info(f"평균 평점: {analysis['average_rating']:.2f}점" if analysis['average_rating'] else "평점 없음")
    logger.info("\n선호 장르:")
    for fav in analysis['favorite_genres']:
        logger.info(f"  {fav['genre']}: {fav['count']}권")

    logger.info("="*70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train book club recommender system")
    parser.add_argument("--num_members", type=int, default=100, help="Number of members")
    parser.add_argument("--num_books", type=int, default=500, help="Number of books")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save_path", type=str,
                       default="saved_models/book_club_recommender.pth",
                       help="Model save path")

    args = parser.parse_args()

    # 모델 학습
    recommender, dataset = train_book_club_recommender(
        num_members=args.num_members,
        num_books=args.num_books,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        save_path=args.save_path
    )

    # 추천 테스트
    test_book_club_recommendations(recommender, dataset)


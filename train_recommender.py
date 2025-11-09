"""
추천 모델 학습 스크립트
샘플 데이터로 VAE 기반 추천 모델 학습
"""
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import logging
from pathlib import Path
from typing import Tuple

from app.recommendation_model import RecommenderSystem, vae_loss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SyntheticUserItemDataset(Dataset):
    """합성 사용자-아이템 상호작용 데이터셋"""

    def __init__(self, num_users: int = 1000, num_items: int = 500, sparsity: float = 0.95):
        """
        Args:
            num_users: 사용자 수
            num_items: 아이템 수
            sparsity: 희소성 (1에 가까울수록 희소)
        """
        self.num_users = num_users
        self.num_items = num_items

        logger.info(f"Generating synthetic data: {num_users} users, {num_items} items")

        # 사용자-아이템 상호작용 행렬 생성
        # 현실적인 패턴을 만들기 위해 클러스터링 사용
        self.data = self._generate_realistic_data(num_users, num_items, sparsity)

        logger.info(f"Data sparsity: {np.sum(self.data == 0) / self.data.size:.2%}")

    def _generate_realistic_data(
        self,
        num_users: int,
        num_items: int,
        sparsity: float
    ) -> np.ndarray:
        """현실적인 사용자-아이템 상호작용 데이터 생성"""

        # 사용자와 아이템을 여러 클러스터로 나눔
        num_user_clusters = 5
        num_item_clusters = 10

        user_clusters = np.random.randint(0, num_user_clusters, num_users)
        item_clusters = np.random.randint(0, num_item_clusters, num_items)

        # 클러스터 간 친화도 행렬
        cluster_affinity = np.random.rand(num_user_clusters, num_item_clusters)

        # 상호작용 행렬 생성
        data = np.zeros((num_users, num_items))

        for user_id in range(num_users):
            user_cluster = user_clusters[user_id]

            # 이 사용자가 상호작용할 아이템 수 (power law 분포)
            num_interactions = int(np.random.pareto(1.5) * 5 + 1)
            num_interactions = min(num_interactions, int(num_items * (1 - sparsity)))

            # 클러스터 친화도에 따라 아이템 선택 확률 계산
            item_probs = np.array([
                cluster_affinity[user_cluster, item_clusters[i]]
                for i in range(num_items)
            ])
            item_probs = item_probs / item_probs.sum()

            # 아이템 샘플링
            interacted_items = np.random.choice(
                num_items,
                size=num_interactions,
                replace=False,
                p=item_probs
            )

            data[user_id, interacted_items] = 1.0

        return data

    def __len__(self) -> int:
        return self.num_users

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.FloatTensor(self.data[idx])


def train_recommender(
    num_users: int = 1000,
    num_items: int = 500,
    hidden_dims: list = [600, 200],
    latent_dim: int = 200,
    batch_size: int = 64,
    num_epochs: int = 50,
    learning_rate: float = 1e-3,
    save_path: str = "saved_models/recommender_vae.pth"
):
    """
    추천 모델 학습

    Args:
        num_users: 사용자 수
        num_items: 아이템 수
        hidden_dims: 은닉층 차원
        latent_dim: 잠재 공간 차원
        batch_size: 배치 크기
        num_epochs: 에포크 수
        learning_rate: 학습률
        save_path: 모델 저장 경로
    """
    # 디바이스 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on {device}")

    # 데이터셋 생성
    logger.info("Creating dataset...")
    dataset = SyntheticUserItemDataset(
        num_users=num_users,
        num_items=num_items,
        sparsity=0.95
    )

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
    logger.info("Initializing model...")
    recommender = RecommenderSystem(
        num_items=num_items,
        num_users=num_users,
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
    return recommender


def test_recommendations(recommender: RecommenderSystem, num_items: int = 500):
    """추천 시스템 테스트"""
    logger.info("\n" + "="*60)
    logger.info("Testing Recommendation System")
    logger.info("="*60)

    # 테스트 사용자 히스토리 생성
    test_history = np.random.choice(num_items, size=20, replace=False).tolist()

    logger.info(f"\nTest user history (sample): {test_history[:10]}...")

    # 추천 생성
    recommendations = recommender.recommend(
        user_history=test_history,
        top_k=10,
        exclude_history=True
    )

    logger.info("\nTop 10 Recommendations:")
    for rec in recommendations:
        logger.info(
            f"  Rank {rec['rank']}: Item {rec['item_id']} "
            f"(Score: {rec['score']:.4f}) - {rec['metadata']['title']}"
        )

    # 유사 아이템 찾기
    test_item_id = test_history[0]
    similar_items = recommender.get_similar_items(test_item_id, top_k=5)

    logger.info(f"\nItems similar to Item {test_item_id}:")
    for item in similar_items:
        logger.info(
            f"  Rank {item['rank']}: Item {item['item_id']} "
            f"(Similarity: {item['similarity_score']:.4f}) - "
            f"{item['metadata']['title']}"
        )

    logger.info("="*60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train VAE-based recommender system")
    parser.add_argument("--num_users", type=int, default=1000, help="Number of users")
    parser.add_argument("--num_items", type=int, default=500, help="Number of items")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save_path", type=str,
                       default="saved_models/recommender_vae.pth",
                       help="Model save path")

    args = parser.parse_args()

    # 모델 학습
    recommender = train_recommender(
        num_users=args.num_users,
        num_items=args.num_items,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        save_path=args.save_path
    )

    # 추천 테스트
    test_recommendations(recommender, num_items=args.num_items)


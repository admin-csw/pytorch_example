"""
VAE(Variational Autoencoder) 기반 협업 필터링 추천 모델
사용자-아이템 상호작용 데이터를 기반으로 개인화된 추천 제공
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class MultiVAE(nn.Module):
    """
    Variational Autoencoder for Collaborative Filtering

    참고: "Variational Autoencoders for Collaborative Filtering" (Liang et al., 2018)
    """

    def __init__(
        self,
        num_items: int,
        hidden_dims: List[int] = [600, 200],
        latent_dim: int = 200,
        dropout: float = 0.5
    ):
        """
        Args:
            num_items: 전체 아이템 수
            hidden_dims: 인코더/디코더의 은닉층 차원 리스트
            latent_dim: 잠재 공간(latent space)의 차원
            dropout: 드롭아웃 비율
        """
        super(MultiVAE, self).__init__()

        self.num_items = num_items
        self.latent_dim = latent_dim
        self.dropout = dropout

        # Encoder 구축
        encoder_layers = []
        input_dim = num_items

        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh()
            ])
            input_dim = hidden_dim

        self.encoder = nn.Sequential(*encoder_layers)

        # 잠재 공간을 위한 평균과 분산
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder 구축
        decoder_layers = []
        input_dim = latent_dim

        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh()
            ])
            input_dim = hidden_dim

        decoder_layers.append(nn.Linear(hidden_dims[0], num_items))
        self.decoder = nn.Sequential(*decoder_layers)

        # 정규화를 위한 드롭아웃
        self.dropout_layer = nn.Dropout(dropout)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        입력을 잠재 공간으로 인코딩

        Args:
            x: 사용자-아이템 상호작용 벡터 (batch_size, num_items)

        Returns:
            mu: 잠재 변수의 평균 (batch_size, latent_dim)
            logvar: 잠재 변수의 로그 분산 (batch_size, latent_dim)
        """
        # 입력 정규화 (L2 normalization)
        x = F.normalize(x, p=2, dim=1)
        x = self.dropout_layer(x)

        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + std * epsilon

        Args:
            mu: 평균
            logvar: 로그 분산

        Returns:
            z: 샘플링된 잠재 변수
        """
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        잠재 변수를 아이템 공간으로 디코딩

        Args:
            z: 잠재 변수 (batch_size, latent_dim)

        Returns:
            아이템 점수 (batch_size, num_items)
        """
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        전방 전파

        Args:
            x: 사용자-아이템 상호작용 벡터

        Returns:
            recon_x: 재구성된 아이템 점수
            mu: 잠재 변수의 평균
            logvar: 잠재 변수의 로그 분산
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    anneal: float = 1.0
) -> torch.Tensor:
    """
    VAE 손실 함수: 재구성 손실 + KL Divergence

    Args:
        recon_x: 재구성된 출력
        x: 원본 입력
        mu: 잠재 변수의 평균
        logvar: 잠재 변수의 로그 분산
        anneal: KL annealing 파라미터

    Returns:
        총 손실
    """
    # Multinomial likelihood (재구성 손실)
    recon_loss = -torch.mean(torch.sum(F.log_softmax(recon_x, dim=1) * x, dim=-1))

    # KL Divergence
    kld = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    return recon_loss + anneal * kld


class RecommenderSystem:
    """VAE 기반 추천 시스템 래퍼 클래스"""

    def __init__(
        self,
        num_items: int,
        num_users: int = 1000,
        hidden_dims: List[int] = [600, 200],
        latent_dim: int = 200,
        dropout: float = 0.5,
        device: str = None
    ):
        """
        Args:
            num_items: 전체 아이템 수
            num_users: 전체 사용자 수
            hidden_dims: 은닉층 차원
            latent_dim: 잠재 공간 차원
            dropout: 드롭아웃 비율
            device: 디바이스 ('cuda' 또는 'cpu')
        """
        self.num_items = num_items
        self.num_users = num_users

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Initializing RecommenderSystem on {self.device}")

        # 모델 초기화
        self.model = MultiVAE(
            num_items=num_items,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout
        ).to(self.device)

        # 아이템 메타데이터 (실제로는 DB나 파일에서 로드)
        self.item_metadata = self._initialize_item_metadata()

        # 모델을 평가 모드로 설정
        self.model.eval()

    def _initialize_item_metadata(self) -> Dict[int, Dict]:
        """아이템 메타데이터 초기화 (예시)"""
        # 실제 환경에서는 데이터베이스나 파일에서 로드
        return {
            i: {
                "item_id": i,
                "title": f"Item_{i}",
                "category": f"Category_{i % 10}",
                "description": f"Description for item {i}"
            }
            for i in range(self.num_items)
        }

    def load_weights(self, model_path: str):
        """사전 학습된 가중치 로드"""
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
    def recommend(
        self,
        user_history: List[int],
        top_k: int = 10,
        exclude_history: bool = True
    ) -> List[Dict]:
        """
        사용자 히스토리를 기반으로 아이템 추천

        Args:
            user_history: 사용자가 상호작용한 아이템 ID 리스트
            top_k: 추천할 아이템 수
            exclude_history: 이미 본 아이템 제외 여부

        Returns:
            추천 아이템 리스트 (메타데이터 포함)
        """
        self.model.eval()

        # 사용자-아이템 상호작용 벡터 생성
        user_vector = torch.zeros(self.num_items, device=self.device)
        valid_items = [item_id for item_id in user_history if 0 <= item_id < self.num_items]

        if len(valid_items) == 0:
            logger.warning("No valid items in user history")
            # 랜덤 추천
            recommendations = np.random.choice(self.num_items, min(top_k, self.num_items), replace=False).tolist()
        else:
            user_vector[valid_items] = 1.0
            user_vector = user_vector.unsqueeze(0)  # (1, num_items)

            # 모델 추론
            recon_x, _, _ = self.model(user_vector)
            scores = recon_x[0].cpu().numpy()

            # 이미 본 아이템 제외
            if exclude_history:
                scores[valid_items] = -np.inf

            # Top-K 추출
            top_indices = np.argsort(scores)[::-1][:top_k]
            recommendations = top_indices.tolist()

        # 메타데이터와 함께 결과 반환
        results = []
        for rank, item_id in enumerate(recommendations, 1):
            item_info = self.item_metadata.get(item_id, {})
            results.append({
                "rank": rank,
                "item_id": item_id,
                "score": float(scores[item_id]) if 'scores' in locals() else 0.0,
                "metadata": item_info
            })

        return results

    @torch.no_grad()
    def get_similar_items(self, item_id: int, top_k: int = 10) -> List[Dict]:
        """
        특정 아이템과 유사한 아이템 찾기

        Args:
            item_id: 기준 아이템 ID
            top_k: 유사한 아이템 수

        Returns:
            유사 아이템 리스트
        """
        self.model.eval()

        if not (0 <= item_id < self.num_items):
            logger.error(f"Invalid item_id: {item_id}")
            return []

        # 단일 아이템을 입력으로 사용
        item_vector = torch.zeros(self.num_items, device=self.device)
        item_vector[item_id] = 1.0
        item_vector = item_vector.unsqueeze(0)

        # 모델 추론
        recon_x, _, _ = self.model(item_vector)
        scores = recon_x[0].cpu().numpy()

        # 자기 자신 제외
        scores[item_id] = -np.inf

        # Top-K 추출
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, similar_item_id in enumerate(top_indices, 1):
            item_info = self.item_metadata.get(similar_item_id, {})
            results.append({
                "rank": rank,
                "item_id": similar_item_id,
                "similarity_score": float(scores[similar_item_id]),
                "metadata": item_info
            })

        return results

    def train_step(
        self,
        train_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        anneal: float = 1.0
    ) -> float:
        """
        단일 학습 스텝

        Args:
            train_loader: 학습 데이터 로더
            optimizer: 옵티마이저
            anneal: KL annealing 파라미터

        Returns:
            평균 손실
        """
        self.model.train()
        total_loss = 0.0

        for batch_idx, data in enumerate(train_loader):
            data = data.to(self.device)
            optimizer.zero_grad()

            recon_batch, mu, logvar = self.model(data)
            loss = vae_loss(recon_batch, data, mu, logvar, anneal)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)


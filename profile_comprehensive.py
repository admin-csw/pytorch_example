"""
포괄적인 GPU 프로파일링 스크립트
- 이미지 분류 (ResNet18)
- 추천 시스템 (VAE)
- 독서 모임 추천 시스템
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import time
import sys
import argparse

# NVTX 지원 (Nsight Systems 마커용)
try:
    import torch.cuda.nvtx as nvtx
    NVTX_AVAILABLE = True
except ImportError:
    NVTX_AVAILABLE = False
    print("Warning: NVTX not available. Some profiling features will be limited.")


class SimpleVAE(nn.Module):
    """간단한 VAE 모델 (추천 시스템 시뮬레이션)"""
    def __init__(self, num_items=500, latent_dim=128):
        super(SimpleVAE, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(num_items, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, num_items)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    """VAE 손실 함수"""
    BCE = nn.functional.binary_cross_entropy_with_logits(
        recon_x, x, reduction='sum'
    )
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


def mark_nvtx(name):
    """NVTX 마커 래퍼"""
    if NVTX_AVAILABLE:
        return nvtx.range(name)
    else:
        # NVTX가 없을 때는 더미 컨텍스트 매니저
        from contextlib import contextmanager
        @contextmanager
        def dummy():
            yield
        return dummy()


def profile_image_classification(device, batch_size=32, num_iterations=50):
    """이미지 분류 모델 프로파일링"""
    print(f"\n{'='*70}")
    print(f"[1] 이미지 분류 프로파일링 (ResNet18)")
    print(f"    배치 크기: {batch_size}, 반복: {num_iterations}")
    print(f"{'='*70}")

    with mark_nvtx("Image Classification Setup"):
        # ResNet18 모델 로드
        model = models.resnet18(weights=None).to(device)
        model.eval()

        # 더미 입력 데이터
        dummy_input = torch.randn(batch_size, 3, 224, 224, device=device)

    # Warm-up
    print("  - Warm-up 중...")
    with mark_nvtx("Warmup - Image Classification"):
        with torch.no_grad():
            for _ in range(5):
                _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 추론 실행
    print(f"  - 추론 {num_iterations}회 실행 중...")
    start_time = time.time()

    with torch.no_grad():
        for i in range(num_iterations):
            with mark_nvtx(f"Inference Batch {i+1}"):
                output = model(dummy_input)

            if (i + 1) % 10 == 0:
                print(f"    진행: {i+1}/{num_iterations}")

    if device.type == 'cuda':
        torch.cuda.synchronize()

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_iterations
    throughput = (batch_size * num_iterations) / total_time

    print(f"\n  결과:")
    print(f"    - 총 시간: {total_time:.4f}초")
    print(f"    - 평균 배치 시간: {avg_time*1000:.2f}ms")
    print(f"    - 처리량: {throughput:.2f} images/sec")
    print(f"{'='*70}\n")


def profile_recommender_inference(device, batch_size=64, num_items=500, num_iterations=50):
    """추천 시스템 추론 프로파일링"""
    print(f"\n{'='*70}")
    print(f"[2] 추천 시스템 추론 프로파일링 (VAE)")
    print(f"    배치 크기: {batch_size}, 아이템 수: {num_items}, 반복: {num_iterations}")
    print(f"{'='*70}")

    with mark_nvtx("Recommender Setup"):
        # VAE 모델 생성
        model = SimpleVAE(num_items=num_items, latent_dim=128).to(device)
        model.eval()

        # 더미 사용자 히스토리 (희소 벡터)
        dummy_input = torch.zeros(batch_size, num_items, device=device)
        # 각 사용자당 10-20개 아이템 상호작용 시뮬레이션
        for i in range(batch_size):
            num_interactions = torch.randint(10, 21, (1,)).item()
            indices = torch.randint(0, num_items, (num_interactions,))
            dummy_input[i, indices] = 1.0

    # Warm-up
    print("  - Warm-up 중...")
    with mark_nvtx("Warmup - Recommender"):
        with torch.no_grad():
            for _ in range(5):
                _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 추론 실행
    print(f"  - 추론 {num_iterations}회 실행 중...")
    start_time = time.time()

    with torch.no_grad():
        for i in range(num_iterations):
            with mark_nvtx(f"Recommender Inference {i+1}"):
                recon_batch, mu, logvar = model(dummy_input)

            if (i + 1) % 10 == 0:
                print(f"    진행: {i+1}/{num_iterations}")

    if device.type == 'cuda':
        torch.cuda.synchronize()

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_iterations
    throughput = (batch_size * num_iterations) / total_time

    print(f"\n  결과:")
    print(f"    - 총 시간: {total_time:.4f}초")
    print(f"    - 평균 배치 시간: {avg_time*1000:.2f}ms")
    print(f"    - 처리량: {throughput:.2f} users/sec")
    print(f"{'='*70}\n")


def profile_recommender_training(device, batch_size=64, num_items=500, num_iterations=30):
    """추천 시스템 학습 프로파일링"""
    print(f"\n{'='*70}")
    print(f"[3] 추천 시스템 학습 프로파일링 (VAE)")
    print(f"    배치 크기: {batch_size}, 아이템 수: {num_items}, 반복: {num_iterations}")
    print(f"{'='*70}")

    with mark_nvtx("Training Setup"):
        # VAE 모델 생성
        model = SimpleVAE(num_items=num_items, latent_dim=128).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 더미 학습 데이터
        dummy_input = torch.zeros(batch_size, num_items, device=device)
        for i in range(batch_size):
            num_interactions = torch.randint(10, 21, (1,)).item()
            indices = torch.randint(0, num_items, (num_interactions,))
            dummy_input[i, indices] = 1.0

    # Warm-up
    print("  - Warm-up 중...")
    with mark_nvtx("Warmup - Training"):
        for _ in range(3):
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(dummy_input)
            loss = vae_loss(recon_batch, dummy_input, mu, logvar)
            loss.backward()
            optimizer.step()

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 학습 실행
    print(f"  - 학습 {num_iterations}회 실행 중...")
    start_time = time.time()

    for i in range(num_iterations):
        with mark_nvtx(f"Training Step {i+1}"):
            optimizer.zero_grad()

            with mark_nvtx("Forward Pass"):
                recon_batch, mu, logvar = model(dummy_input)
                loss = vae_loss(recon_batch, dummy_input, mu, logvar)

            with mark_nvtx("Backward Pass"):
                loss.backward()

            with mark_nvtx("Optimizer Step"):
                optimizer.step()

        if (i + 1) % 10 == 0:
            print(f"    진행: {i+1}/{num_iterations}, Loss: {loss.item():.2f}")

    if device.type == 'cuda':
        torch.cuda.synchronize()

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_iterations

    print(f"\n  결과:")
    print(f"    - 총 시간: {total_time:.4f}초")
    print(f"    - 평균 스텝 시간: {avg_time*1000:.2f}ms")
    print(f"    - 최종 Loss: {loss.item():.4f}")
    print(f"{'='*70}\n")


def profile_mixed_precision(device, batch_size=32, num_iterations=50):
    """Mixed Precision 학습 프로파일링 (FP16)"""
    if device.type != 'cuda':
        print("\n[Skip] Mixed precision은 CUDA에서만 사용 가능합니다.\n")
        return

    print(f"\n{'='*70}")
    print(f"[4] Mixed Precision 학습 프로파일링 (FP16)")
    print(f"    배치 크기: {batch_size}, 반복: {num_iterations}")
    print(f"{'='*70}")

    with mark_nvtx("Mixed Precision Setup"):
        # 모델 생성
        model = models.resnet18(weights=None).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        # GradScaler (Mixed Precision용)
        scaler = torch.cuda.amp.GradScaler()

        # 더미 데이터
        dummy_input = torch.randn(batch_size, 3, 224, 224, device=device)
        dummy_target = torch.randint(0, 1000, (batch_size,), device=device)

    # Warm-up
    print("  - Warm-up 중...")
    with mark_nvtx("Warmup - Mixed Precision"):
        for _ in range(3):
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                output = model(dummy_input)
                loss = criterion(output, dummy_target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    torch.cuda.synchronize()

    # 학습 실행
    print(f"  - 학습 {num_iterations}회 실행 중...")
    start_time = time.time()

    for i in range(num_iterations):
        with mark_nvtx(f"Mixed Precision Step {i+1}"):
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                output = model(dummy_input)
                loss = criterion(output, dummy_target)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if (i + 1) % 10 == 0:
            print(f"    진행: {i+1}/{num_iterations}, Loss: {loss.item():.4f}")

    torch.cuda.synchronize()

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_iterations

    print(f"\n  결과:")
    print(f"    - 총 시간: {total_time:.4f}초")
    print(f"    - 평균 스텝 시간: {avg_time*1000:.2f}ms")
    print(f"{'='*70}\n")


def print_system_info():
    """시스템 정보 출력"""
    print(f"\n{'='*70}")
    print("시스템 정보")
    print(f"{'='*70}")
    print(f"PyTorch 버전: {torch.__version__}")
    print(f"CUDA 사용 가능: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA 버전: {torch.version.cuda}")
        print(f"cuDNN 버전: {torch.backends.cudnn.version()}")
        print(f"GPU 디바이스: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 메모리: {props.total_memory / 1024**3:.2f} GB")
        print(f"GPU 컴퓨트 능력: {props.major}.{props.minor}")

    print(f"NVTX 사용 가능: {NVTX_AVAILABLE}")
    print(f"{'='*70}\n")


def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description='PyTorch GPU 프로파일링')
    parser.add_argument('--mode', type=str, default='all',
                      choices=['all', 'image', 'recommender_inf', 'recommender_train', 'mixed_precision'],
                      help='프로파일링 모드 선택')
    parser.add_argument('--batch-size', type=int, default=32,
                      help='배치 크기 (기본: 32)')
    parser.add_argument('--iterations', type=int, default=50,
                      help='반복 횟수 (기본: 50)')

    args = parser.parse_args()

    # 시스템 정보 출력
    print_system_info()

    # 디바이스 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 디바이스: {device}\n")

    # 프로파일링 실행
    if args.mode == 'all':
        profile_image_classification(device, batch_size=args.batch_size,
                                    num_iterations=args.iterations)
        profile_recommender_inference(device, batch_size=64,
                                     num_iterations=args.iterations)
        profile_recommender_training(device, batch_size=64,
                                    num_iterations=30)
        profile_mixed_precision(device, batch_size=args.batch_size,
                               num_iterations=args.iterations)
    elif args.mode == 'image':
        profile_image_classification(device, batch_size=args.batch_size,
                                    num_iterations=args.iterations)
    elif args.mode == 'recommender_inf':
        profile_recommender_inference(device, batch_size=64,
                                     num_iterations=args.iterations)
    elif args.mode == 'recommender_train':
        profile_recommender_training(device, batch_size=64,
                                    num_iterations=args.iterations)
    elif args.mode == 'mixed_precision':
        profile_mixed_precision(device, batch_size=args.batch_size,
                               num_iterations=args.iterations)

    print("\n✅ 프로파일링 완료!")


if __name__ == "__main__":
    main()


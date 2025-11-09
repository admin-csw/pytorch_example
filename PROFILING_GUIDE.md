# GPU 프로파일링 가이드

NVIDIA Nsight Systems를 사용한 PyTorch GPU 성능 분석 가이드입니다.

## 📋 목차

1. [환경 설정](#환경-설정)
2. [빠른 시작](#빠른-시작)
3. [프로파일링 모드](#프로파일링-모드)
4. [결과 분석](#결과-분석)
5. [고급 사용법](#고급-사용법)
6. [최적화 팁](#최적화-팁)

## 🛠️ 환경 설정

### 1. Nsight Systems 설치

```bash
# 최신 버전 다운로드
wget https://developer.download.nvidia.com/devtools/nsight-systems/2025_3/nsight-systems-2025.3.2_2025.3.2.5-1_amd64.deb

# 설치
sudo dpkg -i nsight-systems-*.deb

# 버전 확인
nsys --version
```

### 2. 환경 준비

```bash
# 프로젝트 디렉토리로 이동
cd /home/admin_cyberseowon_com/workspace/pytorch_example

# 가상 환경 활성화
source venv/bin/activate

# 스크립트 실행 권한 부여
chmod +x run_profiling.sh
```

## 🚀 빠른 시작

### 방법 1: 인터랙티브 스크립트 (권장)

```bash
./run_profiling.sh
```

대화형 메뉴에서 프로파일링 모드를 선택합니다:
1. 전체 프로파일링
2. 이미지 분류만
3. 추천 시스템 추론만
4. 추천 시스템 학습만
5. Mixed Precision (FP16)

### 방법 2: 직접 실행

```bash
# 전체 프로파일링
nsys profile \
    -o profiling_results/my_profile \
    --trace=cuda,cudnn,cublas,nvtx \
    python profile_comprehensive.py --mode=all

# 이미지 분류만
nsys profile \
    -o profiling_results/image_profile \
    --trace=cuda,cudnn,cublas,nvtx \
    python profile_comprehensive.py --mode=image

# 추천 시스템 추론
nsys profile \
    -o profiling_results/recommender_profile \
    --trace=cuda,cudnn,cublas,nvtx \
    python profile_comprehensive.py --mode=recommender_inf
```

### 방법 3: Python 스크립트만 실행 (프로파일링 없이)

```bash
# 전체 실행
python profile_comprehensive.py --mode=all

# 특정 모드만
python profile_comprehensive.py --mode=image --batch-size=64 --iterations=100
```

## 📊 프로파일링 모드

### 1. 이미지 분류 (`image`)

**대상**: ResNet18 모델  
**측정**: 추론 성능

```bash
python profile_comprehensive.py --mode=image --batch-size=32 --iterations=50
```

**측정 항목**:
- 배치 처리 시간
- GPU 커널 실행 시간
- cuDNN 연산 비율
- 처리량 (images/sec)

### 2. 추천 시스템 추론 (`recommender_inf`)

**대상**: VAE 기반 추천 모델  
**측정**: 추론 성능

```bash
python profile_comprehensive.py --mode=recommender_inf --iterations=50
```

**측정 항목**:
- 인코더/디코더 성능
- 희소 행렬 처리
- 사용자 처리량 (users/sec)

### 3. 추천 시스템 학습 (`recommender_train`)

**대상**: VAE 기반 추천 모델  
**측정**: 학습 성능

```bash
python profile_comprehensive.py --mode=recommender_train --iterations=30
```

**측정 항목**:
- Forward/Backward pass 시간
- Optimizer 단계
- Loss 계산
- 그래디언트 연산

### 4. Mixed Precision (`mixed_precision`)

**대상**: ResNet18 (FP16)  
**측정**: Mixed Precision 학습 성능

```bash
python profile_comprehensive.py --mode=mixed_precision --batch-size=32 --iterations=50
```

**측정 항목**:
- FP16 vs FP32 성능 비교
- GradScaler 오버헤드
- 메모리 사용량

### 5. 전체 프로파일링 (`all`)

모든 모드를 순차적으로 실행합니다.

```bash
python profile_comprehensive.py --mode=all
```

## 📈 결과 분석

### 1. 생성된 파일

프로파일링 실행 후 다음 파일들이 생성됩니다:

```
profiling_results/
├── comprehensive_20231109_143022.nsys-rep     # Nsight Systems 리포트
├── comprehensive_20231109_143022.sqlite       # SQLite 데이터베이스
├── comprehensive_20231109_143022_cuda_api.txt # CUDA API 통계
└── comprehensive_20231109_143022_gpu_kernels.txt # GPU 커널 통계
```

### 2. GUI로 시각화 (권장)

**로컬 머신에 Nsight Systems가 설치된 경우**:

1. `.nsys-rep` 파일을 로컬로 다운로드
2. Nsight Systems GUI로 열기
3. 타임라인 뷰에서 분석

**다운로드 방법**:
```bash
# scp 사용 (로컬 머신에서 실행)
scp user@server:/path/to/profiling_results/*.nsys-rep ./
```

### 3. 커맨드라인 통계

#### CUDA API 호출 통계

```bash
nsys stats profiling_results/your_profile.nsys-rep \
    --report cuda_api_sum \
    --format table
```

**출력 예시**:
```
Time(%)  Total Time(ns)  Num Calls  Avg(ns)     Med(ns)     Name
-------  --------------  ---------  ----------  ----------  ----
 45.2    1,234,567,890        100  12,345,678  12,000,000  cudaLaunchKernel
 23.5      567,890,123         50  11,357,802  11,200,000  cudaMemcpy
 ...
```

#### GPU 커널 실행 통계

```bash
nsys stats profiling_results/your_profile.nsys-rep \
    --report cuda_gpu_kern_sum \
    --format table
```

**출력 예시**:
```
Time(%)  Total Time(ns)  Instances  Avg(ns)     Med(ns)     Name
-------  --------------  ---------  ----------  ----------  ----
 52.3    2,345,678,901        100  23,456,789  23,000,000  volta_scudnn_128x...
 18.7      987,654,321         50  19,753,086  19,500,000  maxwell_sgemm_...
 ...
```

#### cuDNN 연산 통계

```bash
nsys stats profiling_results/your_profile.nsys-rep \
    --report cudnn_api_sum \
    --format table
```

#### NVTX 마커 통계

```bash
nsys stats profiling_results/your_profile.nsys-rep \
    --report nvtx_sum \
    --format table
```

**NVTX 마커**는 코드에서 다음과 같이 사용됩니다:
```python
with torch.cuda.nvtx.range("My Operation"):
    # 연산 실행
```

### 4. CSV로 내보내기

```bash
# 모든 통계를 CSV로 저장
nsys stats profiling_results/your_profile.nsys-rep \
    --report all \
    --format csv \
    --output profiling_results/stats

# 생성된 파일: stats_*.csv
```

### 5. GPU 메모리 분석

```bash
# GPU 메모리 크기 통계
nsys stats profiling_results/your_profile.nsys-rep \
    --report cuda_gpu_mem_size_sum

# GPU 메모리 전송 시간
nsys stats profiling_results/your_profile.nsys-rep \
    --report cuda_gpu_mem_time_sum
```

## 🔍 고급 사용법

### 1. 특정 커널만 프로파일링

```bash
# 정규식으로 커널 필터링
nsys profile \
    --capture-range=cudaProfilerApi \
    -o output \
    python your_script.py
```

코드에서 다음과 같이 사용:
```python
import torch

# 프로파일링 시작
torch.cuda.cudart().cudaProfilerStart()

# 프로파일링할 코드
model(input)

# 프로파일링 종료
torch.cuda.cudart().cudaProfilerStop()
```

### 2. PyTorch Profiler와 통합

```python
import torch
from torch.profiler import profile, ProfilerActivity, tensorboard_trace_handler

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
    on_trace_ready=tensorboard_trace_handler('./log/profiler'),
    record_shapes=True,
    profile_memory=True,
    with_stack=True
) as prof:
    for step in range(10):
        model(input)
        prof.step()

# TensorBoard로 시각화
# tensorboard --logdir=./log/profiler
```

### 3. 메모리 프로파일링

```bash
# GPU 메모리 사용 추적
nsys profile \
    --cuda-memory-usage=true \
    --gpu-metrics-device=all \
    -o memory_profile \
    python profile_comprehensive.py
```

### 4. 멀티 GPU 프로파일링

```bash
# 모든 GPU 추적
nsys profile \
    --gpu-metrics-device=all \
    --trace=cuda,cudnn,cublas,nvtx \
    -o multi_gpu_profile \
    python distributed_training.py
```

## 💡 최적화 팁

### 1. 병목 지점 찾기

**타임라인 뷰에서 확인할 사항**:
- ✅ GPU 활용도 (높을수록 좋음)
- ❌ CPU-GPU 동기화 (적을수록 좋음)
- ❌ 메모리 복사 (적을수록 좋음)
- ✅ 커널 병합 (많을수록 좋음)

### 2. 일반적인 성능 문제

#### 문제 1: GPU 활용도가 낮음

**원인**:
- 배치 크기가 너무 작음
- 데이터 로딩이 느림
- CPU-GPU 동기화 과다

**해결책**:
```python
# 배치 크기 증가
batch_size = 64  # 32 → 64

# 데이터 로딩 병렬화
dataloader = DataLoader(dataset, num_workers=4, pin_memory=True)

# 불필요한 동기화 제거
with torch.no_grad():  # 그래디언트 계산 비활성화
    output = model(input)
```

#### 문제 2: 메모리 복사 시간이 큼

**원인**:
- CPU-GPU 간 데이터 전송 과다
- 메모리 고정(pinned memory) 미사용

**해결책**:
```python
# 데이터를 GPU에 미리 로드
input = input.to(device, non_blocking=True)

# Pin memory 사용
dataloader = DataLoader(dataset, pin_memory=True)

# 불필요한 CPU 복사 제거
with torch.no_grad():
    output = model(input)  # .cpu() 호출 최소화
```

#### 문제 3: 작은 커널이 많음

**원인**:
- 커널 실행 오버헤드
- 연산 융합 미사용

**해결책**:
```python
# JIT 컴파일 사용
model = torch.jit.script(model)

# torch.compile (PyTorch 2.0+)
model = torch.compile(model)

# 연산 융합
torch.backends.cudnn.benchmark = True  # cuDNN 자동 튜닝
```

### 3. Mixed Precision 활용

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    optimizer.zero_grad()
    
    # FP16으로 자동 변환
    with autocast():
        output = model(input)
        loss = criterion(output, target)
    
    # 그래디언트 스케일링
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

**효과**:
- 메모리 사용량 ~50% 감소
- 학습 속도 2-3배 향상 (최신 GPU에서)

### 4. Gradient Accumulation

```python
# 큰 배치 크기를 시뮬레이션
accumulation_steps = 4

for i, batch in enumerate(dataloader):
    output = model(input)
    loss = criterion(output, target) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**효과**:
- 메모리 부족 문제 해결
- 큰 effective batch size

## 📚 추가 리소스

### NVIDIA 문서
- [Nsight Systems 사용자 가이드](https://docs.nvidia.com/nsight-systems/)
- [PyTorch Performance Tuning](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

### PyTorch 프로파일링
- [PyTorch Profiler Tutorial](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [TensorBoard Plugin](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html)

### 벤치마킹 도구
- **Nsight Systems**: 전체 애플리케이션 프로파일링
- **Nsight Compute**: 커널 레벨 상세 분석
- **PyTorch Profiler**: PyTorch 특화 프로파일링
- **TensorBoard**: 시각화 및 분석

## 🎯 프로파일링 체크리스트

프로파일링 전 확인 사항:

- [ ] NVIDIA 드라이버 최신 버전 설치
- [ ] Nsight Systems 설치 완료
- [ ] PyTorch GPU 버전 설치
- [ ] CUDA/cuDNN 버전 호환성 확인
- [ ] 가상 환경 활성화

프로파일링 시 확인 사항:

- [ ] Warm-up 실행으로 GPU 초기화
- [ ] 충분한 반복 횟수 (통계적 유의성)
- [ ] GPU 동기화 (정확한 시간 측정)
- [ ] NVTX 마커 추가 (구간별 분석)

결과 분석 시 확인 사항:

- [ ] GPU 활용도 (70% 이상 목표)
- [ ] 메모리 사용량 (OOM 방지)
- [ ] 커널 실행 시간 분포
- [ ] CPU-GPU 동기화 오버헤드
- [ ] 병목 지점 식별

## 🔧 트러블슈팅

### 문제: "Permission denied" 오류

```bash
# 스크립트 실행 권한 부여
chmod +x run_profiling.sh
```

### 문제: Nsight Systems가 설치되지 않음

```bash
# Nsight Systems 설치
wget https://developer.download.nvidia.com/devtools/nsight-systems/2025_3/nsight-systems-2025.3.2_2025.3.2.5-1_amd64.deb
sudo dpkg -i nsight-systems-*.deb
```

### 문제: CUDA out of memory

```bash
# 배치 크기 줄이기
python profile_comprehensive.py --batch-size=16

# 또는 Mixed Precision 사용
python profile_comprehensive.py --mode=mixed_precision
```

### 문제: "nsys: command not found"

```bash
# PATH에 nsys 추가
export PATH="/opt/nvidia/nsight-systems/bin:$PATH"

# 또는 직접 경로 지정
/opt/nvidia/nsight-systems/bin/nsys profile ...
```

## 📞 도움말

질문이나 문제가 있으면:
1. `PROFILING_RESULTS.md` 파일 참고
2. `nsys --help` 명령어로 옵션 확인
3. NVIDIA 공식 문서 참조

---

**Happy Profiling! 🚀**


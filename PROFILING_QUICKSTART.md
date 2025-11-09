# GPU 프로파일링 빠른 시작 가이드

## 🚀 3분 안에 시작하기

### 1단계: 환경 확인

```bash
# CUDA 확인
nvidia-smi

# Nsight Systems 설치 여부 확인
nsys --version
```

**Nsight Systems가 없다면?**
```bash
# 다운로드 및 설치
wget https://developer.download.nvidia.com/devtools/nsight-systems/2025_3/nsight-systems-2025.3.2_2025.3.2.5-1_amd64.deb
sudo dpkg -i nsight-systems-*.deb
```

### 2단계: 프로파일링 실행

#### 방법 A: 인터랙티브 메뉴 (추천)

```bash
cd /home/admin_cyberseowon_com/workspace/pytorch_example
./run_profiling.sh
```

메뉴에서 선택:
- `1` - 전체 프로파일링 (모든 모델)
- `2` - 이미지 분류만 (가장 빠름)
- `3` - 추천 시스템 추론
- `4` - 추천 시스템 학습
- `5` - Mixed Precision (FP16)

#### 방법 B: Make 명령어

```bash
# 인터랙티브 프로파일링
make profile

# 빠른 프로파일링 (코드만 실행)
make profile-quick
```

#### 방법 C: 직접 명령어

```bash
# 이미지 분류 프로파일링
nsys profile \
    -o profiling_results/my_test \
    --trace=cuda,cudnn,cublas,nvtx \
    python profile_comprehensive.py --mode=image

# 전체 프로파일링
nsys profile \
    -o profiling_results/full_test \
    --trace=cuda,cudnn,cublas,nvtx \
    python profile_comprehensive.py --mode=all
```

### 3단계: 결과 확인

#### 옵션 A: GUI로 보기 (권장)

1. **`.nsys-rep` 파일 다운로드**
```bash
# 로컬 머신에서 실행
scp user@server:~/workspace/pytorch_example/profiling_results/*.nsys-rep ./
```

2. **Nsight Systems GUI로 열기**
   - 로컬 머신에 [Nsight Systems 설치](https://developer.nvidia.com/nsight-systems)
   - `.nsys-rep` 파일을 Nsight Systems에서 열기
   - 타임라인 뷰에서 GPU 활용도, 커널 실행 시간 확인

#### 옵션 B: 통계 확인 (서버에서)

```bash
# CUDA API 통계
cat profiling_results/*_cuda_api.txt

# GPU 커널 통계
cat profiling_results/*_gpu_kernels.txt
```

#### 옵션 C: 추가 통계 생성

```bash
cd profiling_results

# 모든 통계 한번에 보기
nsys stats *.nsys-rep --report summary

# CUDA API 상세 정보
nsys stats *.nsys-rep --report cuda_api_sum --format table

# GPU 커널 상세 정보
nsys stats *.nsys-rep --report cuda_gpu_kern_sum --format table

# CSV로 내보내기
nsys stats *.nsys-rep --report all --format csv --output stats
```

## 📊 결과 해석

### GPU 활용도

**좋은 결과** ✅:
- GPU 활용도: 70% 이상
- 작은 idle time
- 큰 커널들이 연속적으로 실행

**나쁜 결과** ❌:
- GPU 활용도: 30% 이하
- 많은 idle time
- 작은 커널들이 분산되어 실행

### 주요 지표

```
예시 출력:

Time(%)  Total Time(ns)  Num Calls  Name
-------  --------------  ---------  ----
 45.2    1,234,567,890        100  cudaLaunchKernel     ← GPU 커널 실행
 23.5      567,890,123         50  cudaMemcpy           ← CPU-GPU 전송
 15.3      389,234,567         80  cudaStreamSynchronize ← 동기화
```

**최적화 포인트**:
1. `cudaMemcpy` 시간이 크면 → 데이터 전송 최적화 필요
2. `cudaStreamSynchronize` 많으면 → 불필요한 동기화 제거
3. 작은 커널들이 많으면 → 커널 융합(fusion) 고려

## 🎯 실전 예제

### 예제 1: 이미지 분류 모델 최적화

```bash
# 1. 기준선 측정
python profile_comprehensive.py --mode=image --batch-size=32

# 2. 배치 크기 증가
python profile_comprehensive.py --mode=image --batch-size=64

# 3. Mixed Precision 테스트
python profile_comprehensive.py --mode=mixed_precision --batch-size=64

# 결과 비교
# - 처리량(throughput) 비교
# - GPU 활용도 비교
# - 메모리 사용량 비교
```

### 예제 2: 추천 시스템 최적화

```bash
# 추론 성능 측정
python profile_comprehensive.py --mode=recommender_inf --iterations=100

# 학습 성능 측정
python profile_comprehensive.py --mode=recommender_train --iterations=50
```

### 예제 3: 커스텀 코드 프로파일링

```python
# your_script.py

import torch
import torch.cuda.nvtx as nvtx

# NVTX 마커로 구간 표시
with nvtx.range("Data Loading"):
    data = load_data()

with nvtx.range("Model Inference"):
    output = model(data)

with nvtx.range("Post Processing"):
    result = postprocess(output)
```

실행:
```bash
nsys profile \
    -o my_custom_profile \
    --trace=cuda,nvtx \
    python your_script.py
```

## 🔧 일반적인 문제 해결

### 문제 1: "nsys: command not found"

```bash
# PATH에 추가
export PATH="/opt/nvidia/nsight-systems/bin:$PATH"

# 또는 절대 경로 사용
/opt/nvidia/nsight-systems/bin/nsys --version
```

### 문제 2: "CUDA out of memory"

```bash
# 배치 크기 줄이기
python profile_comprehensive.py --batch-size=16

# 또는 반복 횟수 줄이기
python profile_comprehensive.py --iterations=20
```

### 문제 3: 프로파일링 파일이 너무 큼

```bash
# 샘플링 빈도 조정
nsys profile \
    --sample=cpu \
    --sampling-period=1000000 \
    -o smaller_profile \
    python profile_comprehensive.py --mode=image --iterations=20
```

### 문제 4: 권한 오류

```bash
# 스크립트 실행 권한
chmod +x run_profiling.sh

# 프로파일링 결과 디렉토리
mkdir -p profiling_results
chmod 755 profiling_results
```

## 📚 더 배우기

- **상세 가이드**: [PROFILING_GUIDE.md](PROFILING_GUIDE.md)
- **프로파일링 결과**: [PROFILING_RESULTS.md](PROFILING_RESULTS.md)
- **프로젝트 README**: [README.md](README.md)

## 💡 팁과 트릭

### 1. 빠른 반복 개발

```bash
# 짧은 테스트로 빠르게 반복
python profile_comprehensive.py --mode=image --iterations=10

# 프로파일링 없이 코드만 실행 (디버깅용)
python profile_comprehensive.py --mode=image
```

### 2. 여러 설정 비교

```bash
# 스크립트로 자동화
for bs in 16 32 64; do
    nsys profile \
        -o profiling_results/batch_${bs} \
        python profile_comprehensive.py --mode=image --batch-size=$bs
done

# 결과 비교
for bs in 16 32 64; do
    echo "=== Batch Size: $bs ==="
    nsys stats profiling_results/batch_${bs}.nsys-rep --report summary
done
```

### 3. 특정 함수만 프로파일링

```python
import torch

# 프로파일링 시작
torch.cuda.cudart().cudaProfilerStart()

# 프로파일링할 코드
model(input)

# 프로파일링 종료
torch.cuda.cudart().cudaProfilerStop()
```

실행:
```bash
nsys profile \
    --capture-range=cudaProfilerApi \
    -o selective_profile \
    python your_script.py
```

## 🎓 체크리스트

프로파일링을 시작하기 전:

- [ ] GPU가 사용 가능한가? (`nvidia-smi`)
- [ ] Nsight Systems가 설치되었는가? (`nsys --version`)
- [ ] 가상 환경이 활성화되었는가? (`source venv/bin/activate`)
- [ ] 충분한 디스크 공간이 있는가? (프로파일링 파일은 수백MB 가능)

프로파일링 후:

- [ ] `.nsys-rep` 파일이 생성되었는가?
- [ ] 통계 파일을 확인했는가?
- [ ] GPU 활용도를 확인했는가?
- [ ] 병목 지점을 식별했는가?

---

**🎉 이제 GPU 프로파일링을 시작할 준비가 되었습니다!**

질문이나 문제가 있으면 [PROFILING_GUIDE.md](PROFILING_GUIDE.md)를 참고하세요.


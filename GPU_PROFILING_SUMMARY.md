# GPU 프로파일링 설정 완료! 🎉

## ✅ 설치된 항목

프로젝트에 다음 파일들이 추가되었습니다:

### 1. 프로파일링 스크립트
- **`profile_comprehensive.py`** - 포괄적인 GPU 프로파일링 스크립트
  - 이미지 분류 (ResNet18)
  - 추천 시스템 추론 (VAE)
  - 추천 시스템 학습 (VAE)
  - Mixed Precision (FP16)

### 2. 실행 스크립트
- **`run_profiling.sh`** - 인터랙티브 프로파일링 실행 스크립트
  - 메뉴 기반 선택
  - 자동 통계 생성
  - Nsight Systems 통합

### 3. 문서
- **`PROFILING_GUIDE.md`** - 상세한 프로파일링 가이드
- **`PROFILING_QUICKSTART.md`** - 빠른 시작 가이드
- **`GPU_PROFILING_SUMMARY.md`** (이 파일) - 설정 요약

### 4. Makefile 명령어 추가
- `make profile` - 인터랙티브 프로파일링
- `make profile-quick` - 빠른 프로파일링

## 🚀 사용 방법

### 방법 1: 인터랙티브 메뉴 (가장 쉬움)

```bash
./run_profiling.sh
```

또는

```bash
make profile
```

메뉴에서 원하는 프로파일링 모드를 선택하면 자동으로:
1. Nsight Systems 프로파일링 실행
2. 결과 파일 생성 (`.nsys-rep`, `.sqlite`)
3. 기본 통계 자동 생성

### 방법 2: 직접 명령어

```bash
# 프로파일링 없이 빠른 테스트
python profile_comprehensive.py --mode=image

# Nsight Systems와 함께 프로파일링
nsys profile -o my_profile python profile_comprehensive.py --mode=all
```

### 방법 3: Make 명령어

```bash
# 빠른 프로파일링 (코드만 실행)
make profile-quick

# 인터랙티브 프로파일링
make profile
```

## 📊 프로파일링 모드

| 모드 | 설명 | 추천 용도 |
|------|------|-----------|
| `all` | 모든 모델 프로파일링 | 전체 성능 분석 |
| `image` | 이미지 분류 (ResNet18) | 추론 성능 측정 |
| `recommender_inf` | 추천 시스템 추론 | VAE 추론 최적화 |
| `recommender_train` | 추천 시스템 학습 | VAE 학습 최적화 |
| `mixed_precision` | FP16 학습 | 메모리/속도 최적화 |

## 📁 생성되는 파일

프로파일링 실행 후 `profiling_results/` 디렉토리에 다음 파일들이 생성됩니다:

```
profiling_results/
├── comprehensive_20231109_143022.nsys-rep      # Nsight Systems 리포트
├── comprehensive_20231109_143022.sqlite        # SQLite 데이터베이스
├── comprehensive_20231109_143022_cuda_api.txt  # CUDA API 통계
└── comprehensive_20231109_143022_gpu_kernels.txt # GPU 커널 통계
```

### 파일 설명

1. **`.nsys-rep`** - Nsight Systems GUI로 열 수 있는 프로파일링 리포트
   - 타임라인 뷰
   - GPU 활용도
   - 커널 실행 시간
   - 메모리 전송

2. **`.sqlite`** - 프로파일링 데이터베이스 (통계 생성용)

3. **`_cuda_api.txt`** - CUDA API 호출 통계
   - 각 API 호출 횟수
   - 총 실행 시간
   - 평균/중앙값

4. **`_gpu_kernels.txt`** - GPU 커널 실행 통계
   - 커널별 실행 시간
   - 호출 횟수
   - 성능 병목 식별

## 🔍 결과 확인 방법

### 1. GUI로 확인 (권장)

```bash
# 로컬 머신으로 다운로드 (로컬에서 실행)
scp user@server:~/workspace/pytorch_example/profiling_results/*.nsys-rep ./

# Nsight Systems GUI로 열기
# 파일 → Open → .nsys-rep 파일 선택
```

**Nsight Systems 다운로드**:
https://developer.nvidia.com/nsight-systems

### 2. 통계 파일 확인

```bash
# CUDA API 통계
cat profiling_results/*_cuda_api.txt

# GPU 커널 통계
cat profiling_results/*_gpu_kernels.txt
```

### 3. 추가 통계 생성

```bash
cd profiling_results

# 요약 보기
nsys stats *.nsys-rep --report summary

# CUDA API 상세
nsys stats *.nsys-rep --report cuda_api_sum --format table

# GPU 커널 상세
nsys stats *.nsys-rep --report cuda_gpu_kern_sum --format table

# 모든 통계 CSV로 내보내기
nsys stats *.nsys-rep --report all --format csv --output stats
```

## 💡 빠른 예제

### 예제 1: 이미지 분류 성능 측정

```bash
# 기본 설정
python profile_comprehensive.py --mode=image --batch-size=32 --iterations=50

# 배치 크기 증가
python profile_comprehensive.py --mode=image --batch-size=64 --iterations=50
```

### 예제 2: 추천 시스템 성능 측정

```bash
# 추론 성능
python profile_comprehensive.py --mode=recommender_inf --iterations=100

# 학습 성능
python profile_comprehensive.py --mode=recommender_train --iterations=50
```

### 예제 3: Mixed Precision 효과 비교

```bash
# FP32 (기본)
python profile_comprehensive.py --mode=image --batch-size=32

# FP16 (Mixed Precision)
python profile_comprehensive.py --mode=mixed_precision --batch-size=32
```

### 예제 4: Nsight Systems와 함께 실행

```bash
# 이미지 분류 프로파일링
nsys profile \
    -o profiling_results/image_test \
    --trace=cuda,cudnn,cublas,nvtx \
    python profile_comprehensive.py --mode=image

# 결과 확인
nsys stats profiling_results/image_test.nsys-rep --report summary
```

## 📈 성능 지표 이해하기

### 테스트 결과 예시

```
======================================================================
[1] 이미지 분류 프로파일링 (ResNet18)
    배치 크기: 16, 반복: 10
======================================================================
  결과:
    - 총 시간: 0.2095초
    - 평균 배치 시간: 20.95ms
    - 처리량: 763.65 images/sec
======================================================================
```

### 주요 지표

1. **처리량 (Throughput)**: images/sec, users/sec
   - 높을수록 좋음
   - 배치 크기 증가 시 향상

2. **평균 배치 시간**: ms per batch
   - 낮을수록 좋음
   - 실시간 서비스의 레이턴시와 직결

3. **GPU 활용도**: 0-100%
   - 70% 이상이 목표
   - 낮으면 병목 지점 확인 필요

4. **메모리 사용량**: GB
   - OOM(Out of Memory) 방지
   - 배치 크기 조정에 활용

## 🎯 최적화 체크리스트

프로파일링 후 확인할 사항:

### GPU 활용도
- [ ] GPU 활용도가 70% 이상인가?
- [ ] GPU idle time이 적은가?

### 메모리
- [ ] GPU 메모리가 부족하지 않은가?
- [ ] CPU-GPU 메모리 전송이 적은가?

### 커널 실행
- [ ] 큰 커널들이 연속적으로 실행되는가?
- [ ] 작은 커널들이 많지 않은가?

### 동기화
- [ ] 불필요한 CPU-GPU 동기화가 적은가?
- [ ] cudaStreamSynchronize 호출이 적절한가?

## 🔧 트러블슈팅

### Nsight Systems가 없을 때

```bash
# 설치
wget https://developer.download.nvidia.com/devtools/nsight-systems/2025_3/nsight-systems-2025.3.2_2025.3.2.5-1_amd64.deb
sudo dpkg -i nsight-systems-*.deb

# 버전 확인
nsys --version
```

### CUDA out of memory

```bash
# 배치 크기 줄이기
python profile_comprehensive.py --batch-size=8

# 반복 횟수 줄이기
python profile_comprehensive.py --iterations=20
```

### 권한 오류

```bash
# 스크립트 실행 권한
chmod +x run_profiling.sh

# 디렉토리 생성
mkdir -p profiling_results
```

## 📚 추가 문서

- **상세 가이드**: [PROFILING_GUIDE.md](PROFILING_GUIDE.md)
- **빠른 시작**: [PROFILING_QUICKSTART.md](PROFILING_QUICKSTART.md)
- **기존 결과**: [PROFILING_RESULTS.md](PROFILING_RESULTS.md)
- **프로젝트 README**: [README.md](README.md)

## 🎉 시작하기

이제 프로파일링을 시작할 준비가 완료되었습니다!

```bash
# 가장 쉬운 방법
./run_profiling.sh

# 또는
make profile

# 빠른 테스트
make profile-quick
```

**Happy Profiling! 🚀**

---

## 📞 도움말

- Nsight Systems 문서: https://docs.nvidia.com/nsight-systems/
- PyTorch Profiling: https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- CUDA Best Practices: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

질문이나 문제가 있으면 프로젝트 문서를 참고하거나 이슈를 남겨주세요.


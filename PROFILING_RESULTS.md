# PyTorch 프로파일링 결과 요약

## 시스템 환경
- **GPU**: NVIDIA Tesla P4
- **드라이버**: 580.82.07
- **CUDA**: 13.0 (Runtime: 12.1)
- **PyTorch**: 2.1.0+cu121
- **GPU 메모리**: 7.42 GB

## 설치된 프로파일링 도구
- **Nsight Systems**: 2025.3.2
- **Nsight Compute**: 2025.3.1

## 프로파일링 결과

### 1. 추론 성능 (Inference)
- **모델**: ResNet18
- **배치 크기**: 32
- **반복 횟수**: 100회

#### 성능 지표
- **총 실행 시간**: 3.40초
- **평균 배치 처리 시간**: 34.0ms
- **처리량**: 941 images/sec

#### 생성된 파일
- `pytorch_inference_profile.nsys-rep` (87KB)
- CUDA API 호출, GPU 커널 실행, cuDNN/cuBLAS 연산 추적 포함

### 2. 학습 성능 (Training)
- **모델**: SimpleConvNet (커스텀 CNN)
- **배치 크기**: 16
- **반복 횟수**: 50회

#### 성능 지표
- **총 실행 시간**: 7.21초
- **평균 배치 처리 시간**: 144.2ms
- **Loss 변화**: 2.25 → 0.74 (수렴)

#### 생성된 파일
- `pytorch_training_profile.nsys-rep` (57KB)
- Forward/Backward pass, 옵티마이저 단계 추적 포함

## 프로파일링 리포트 분석 방법

### Nsight Systems 리포트 보기
```bash
# GUI로 보기 (로컬 머신에 Nsight Systems가 설치된 경우)
# 파일을 다운로드하여 Nsight Systems GUI에서 열기

# 커맨드라인 통계 추출
nsys stats pytorch_inference_profile.nsys-rep --report cuda_api_sum
nsys stats pytorch_inference_profile.nsys-rep --report cuda_gpu_kern_sum
nsys stats pytorch_training_profile.nsys-rep --report cuda_api_sum
```

### 주요 추적 정보
리포트에는 다음 정보가 포함됩니다:
- ✅ CUDA API 호출 타이밍
- ✅ GPU 커널 실행 시간
- ✅ cuDNN 연산 (컨볼루션, 활성화 함수)
- ✅ cuBLAS 연산 (행렬 곱셈)
- ✅ NVTX 마커
- ✅ CPU-GPU 동기화 포인트

## 성능 최적화 인사이트

### 추론 최적화
- Tesla P4에서 ResNet18 추론: **941 images/sec**
- 배치 크기 증가로 더 높은 처리량 가능
- Mixed precision (FP16) 사용 시 추가 성능 향상 가능

### 학습 최적화
- Forward + Backward + Optimizer: **144ms/batch**
- Gradient accumulation으로 메모리 효율 개선 가능
- 데이터 로딩 병렬화로 전체 학습 시간 단축 가능

## 다음 단계

### 상세 분석을 위한 추가 명령어

```bash
# CUDA API 통계
nsys stats --report cuda_api_sum pytorch_inference_profile.sqlite

# GPU 커널 통계
nsys stats --report cuda_gpu_kern_sum pytorch_inference_profile.sqlite

# cuDNN 연산 통계
nsys stats --report cudnn_api_sum pytorch_inference_profile.sqlite

# 전체 통계 내보내기
nsys stats --report all pytorch_inference_profile.sqlite --format csv
```

### Nsight Compute 제한사항
- Tesla P4 (Maxwell 아키텍처)는 일부 최신 Nsight Compute 기능 제한
- GPU 성능 카운터 접근에 관리자 권한 필요
- 특정 커널에 대한 상세 분석은 `sudo`로 실행 필요

### 리포트 시각화
리포트 파일(`.nsys-rep`)을 로컬 머신으로 다운로드하여:
1. NVIDIA Nsight Systems GUI로 열기
2. 타임라인 뷰에서 GPU 활용도 확인
3. 병목 지점 식별
4. 커널별 실행 시간 비교

## 테스트 스크립트
- `profile_test.py`: 전체 프로파일링 테스트
- `profile_test_short.py`: 짧은 버전 (Nsight Compute용)

## 프로파일링 명령어 예제

```bash
# Nsight Systems - 추론
nsys profile -o output --trace=cuda,cudnn,cublas,nvtx python profile_test.py inference

# Nsight Systems - 학습
nsys profile -o output --trace=cuda,cudnn,cublas,nvtx python profile_test.py training

# Nsight Compute - 커널 분석 (sudo 필요)
sudo ncu --set basic --kernel-name regex:'maxwell' python profile_test_short.py
```

## 결론
✅ Nsight Systems/Compute 최신 버전 설치 완료
✅ PyTorch GPU 추론 및 학습 프로파일링 성공
✅ 상세 성능 리포트 생성 완료
✅ Tesla P4 GPU 성능 특성 확인

프로파일링을 통해 PyTorch 모델의 성능 병목을 식별하고 최적화할 수 있습니다.


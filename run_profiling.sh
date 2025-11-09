#!/bin/bash
# Nsight Systems 프로파일링 실행 스크립트

set -e

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}   Nsight Systems 프로파일링 실행${NC}"
echo -e "${BLUE}========================================${NC}\n"

# Nsight Systems 설치 확인
if ! command -v nsys &> /dev/null; then
    echo -e "${RED}❌ Nsight Systems가 설치되어 있지 않습니다.${NC}"
    echo -e "${YELLOW}설치 방법:${NC}"
    echo "  wget https://developer.download.nvidia.com/devtools/nsight-systems/2025_3/nsight-systems-2025.3.2_2025.3.2.5-1_amd64.deb"
    echo "  sudo dpkg -i nsight-systems-*.deb"
    exit 1
fi

# 가상 환경 활성화
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}⚠️  가상 환경이 없습니다. setup.sh를 먼저 실행하세요.${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 가상 환경 활성화${NC}"
source venv/bin/activate

# 프로파일링 출력 디렉토리 생성
PROFILE_DIR="profiling_results"
mkdir -p "$PROFILE_DIR"

# 현재 날짜/시간
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo -e "\n${BLUE}프로파일링 모드를 선택하세요:${NC}"
echo "  1) 전체 프로파일링 (이미지 분류 + 추천 시스템)"
echo "  2) 이미지 분류만"
echo "  3) 추천 시스템 추론만"
echo "  4) 추천 시스템 학습만"
echo "  5) Mixed Precision (FP16)"
echo ""
read -p "선택 (1-5): " choice

case $choice in
    1)
        MODE="all"
        OUTPUT_NAME="comprehensive_${TIMESTAMP}"
        echo -e "\n${GREEN}✓ 전체 프로파일링 실행${NC}"
        ;;
    2)
        MODE="image"
        OUTPUT_NAME="image_classification_${TIMESTAMP}"
        echo -e "\n${GREEN}✓ 이미지 분류 프로파일링 실행${NC}"
        ;;
    3)
        MODE="recommender_inf"
        OUTPUT_NAME="recommender_inference_${TIMESTAMP}"
        echo -e "\n${GREEN}✓ 추천 시스템 추론 프로파일링 실행${NC}"
        ;;
    4)
        MODE="recommender_train"
        OUTPUT_NAME="recommender_training_${TIMESTAMP}"
        echo -e "\n${GREEN}✓ 추천 시스템 학습 프로파일링 실행${NC}"
        ;;
    5)
        MODE="mixed_precision"
        OUTPUT_NAME="mixed_precision_${TIMESTAMP}"
        echo -e "\n${GREEN}✓ Mixed Precision 프로파일링 실행${NC}"
        ;;
    *)
        echo -e "${RED}잘못된 선택입니다.${NC}"
        exit 1
        ;;
esac

OUTPUT_FILE="${PROFILE_DIR}/${OUTPUT_NAME}"

echo -e "\n${BLUE}========================================${NC}"
echo -e "${BLUE}   Nsight Systems 실행 중...${NC}"
echo -e "${BLUE}========================================${NC}\n"

# Nsight Systems 프로파일링 실행
nsys profile \
    --output="${OUTPUT_FILE}" \
    --trace=cuda,cudnn,cublas,nvtx,osrt \
    --cuda-memory-usage=true \
    --gpu-metrics-device=all \
    --force-overwrite=true \
    python profile_comprehensive.py --mode="${MODE}"

echo -e "\n${GREEN}========================================${NC}"
echo -e "${GREEN}   프로파일링 완료!${NC}"
echo -e "${GREEN}========================================${NC}\n"

echo -e "생성된 파일:"
echo -e "  📁 ${OUTPUT_FILE}.nsys-rep"
echo -e "  📁 ${OUTPUT_FILE}.sqlite"

echo -e "\n${BLUE}📊 기본 통계 생성 중...${NC}\n"

# 기본 통계 생성
nsys stats "${OUTPUT_FILE}.nsys-rep" \
    --report cuda_api_sum \
    --format table \
    --output "${OUTPUT_FILE}_cuda_api"

nsys stats "${OUTPUT_FILE}.nsys-rep" \
    --report cuda_gpu_kern_sum \
    --format table \
    --output "${OUTPUT_FILE}_gpu_kernels"

echo -e "\n${GREEN}✓ 통계 파일 생성 완료${NC}"
echo -e "  📄 ${OUTPUT_FILE}_cuda_api.txt"
echo -e "  📄 ${OUTPUT_FILE}_gpu_kernels.txt"

echo -e "\n${YELLOW}========================================${NC}"
echo -e "${YELLOW}   결과 확인 방법${NC}"
echo -e "${YELLOW}========================================${NC}\n"

echo "1. GUI로 보기 (로컬 머신에서):"
echo -e "   ${BLUE}${OUTPUT_FILE}.nsys-rep${NC} 파일을 다운로드하여"
echo "   Nsight Systems GUI에서 열기"
echo ""
echo "2. 통계 확인:"
echo -e "   ${BLUE}cat ${OUTPUT_FILE}_cuda_api.txt${NC}"
echo -e "   ${BLUE}cat ${OUTPUT_FILE}_gpu_kernels.txt${NC}"
echo ""
echo "3. 추가 통계 생성:"
echo -e "   ${BLUE}nsys stats ${OUTPUT_FILE}.nsys-rep --report <report_type>${NC}"
echo ""
echo "   사용 가능한 리포트 타입:"
echo "     - cuda_api_sum: CUDA API 호출 요약"
echo "     - cuda_gpu_kern_sum: GPU 커널 실행 요약"
echo "     - cuda_gpu_mem_size_sum: GPU 메모리 사용 요약"
echo "     - cuda_gpu_mem_time_sum: GPU 메모리 전송 시간"
echo "     - nvtx_sum: NVTX 마커 요약"
echo ""

echo -e "${GREEN}✅ 모든 작업 완료!${NC}\n"


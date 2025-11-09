#!/bin/bash
# 프로파일 파일 다운로드용 간단한 웹 서버

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  프로파일 파일 다운로드 서버${NC}"
echo -e "${BLUE}========================================${NC}\n"

# profiling_results 디렉토리로 이동
cd "$(dirname "$0")/profiling_results"

# 파일 목록 확인
echo -e "${GREEN}사용 가능한 프로파일 파일:${NC}"
ls -lh *.nsys-rep 2>/dev/null || echo "  (프로파일 파일이 없습니다)"
echo ""

# 서버 IP 주소 확인
SERVER_IP=$(hostname -I | awk '{print $1}')

echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}  웹 서버 시작${NC}"
echo -e "${YELLOW}========================================${NC}\n"

echo -e "${GREEN}서버가 실행됩니다...${NC}"
echo ""
echo -e "${BLUE}로컬 브라우저에서 다음 주소로 접속하세요:${NC}"
echo ""
echo -e "  ${GREEN}http://${SERVER_IP}:8765/${NC}"
echo ""
echo -e "또는:"
echo ""
echo -e "  ${GREEN}http://localhost:8765/${NC} ${YELLOW}(서버에서 직접 접속 시)${NC}"
echo ""
echo -e "${YELLOW}파일을 다운로드한 후 ${RED}Ctrl+C${YELLOW}를 눌러 서버를 종료하세요.${NC}"
echo ""
echo -e "${BLUE}========================================${NC}\n"

# Python 간단한 HTTP 서버 실행
python3 -m http.server 8765


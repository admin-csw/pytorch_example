#!/bin/bash

# PyTorch Inference Server 실행 스크립트

# 가상 환경 확인
if [ ! -d "venv" ]; then
    echo "❌ 가상 환경이 없습니다. 먼저 setup.sh를 실행하세요:"
    echo "  chmod +x setup.sh"
    echo "  ./setup.sh"
    exit 1
fi

# 가상 환경 활성화
echo "가상 환경 활성화 중..."
source venv/bin/activate

# 서버 실행
echo "PyTorch Inference Server 시작..."
echo "서버 주소: http://localhost:8000"
echo "API 문서: http://localhost:8000/docs"
echo ""
echo "종료하려면 Ctrl+C를 누르세요."
echo ""

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload


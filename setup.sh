#!/bin/bash

# PyTorch Inference Server 환경 설정 스크립트

echo "=== PyTorch Inference Server 환경 설정 ==="
echo ""

# Python 버전 확인
echo "1. Python 버전 확인..."
python3 --version

# python3-venv 설치 확인
echo ""
echo "2. python3-venv 패키지 확인..."
if ! python3 -m venv --help > /dev/null 2>&1; then
    echo "❌ python3-venv가 설치되어 있지 않습니다."
    echo "다음 명령어로 설치해주세요:"
    echo "  sudo apt update"
    echo "  sudo apt install python3.11-venv"
    exit 1
fi
echo "✓ python3-venv 설치됨"

# 가상 환경 생성
echo ""
echo "3. Python 가상 환경 생성..."
if [ -d "venv" ]; then
    echo "⚠ 가상 환경이 이미 존재합니다. 삭제하고 다시 생성하시겠습니까? (y/N)"
    read -r response
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        rm -rf venv
        python3 -m venv venv
        echo "✓ 가상 환경 재생성 완료"
    else
        echo "기존 가상 환경을 사용합니다."
    fi
else
    python3 -m venv venv
    echo "✓ 가상 환경 생성 완료"
fi

# 가상 환경 활성화
echo ""
echo "4. 가상 환경 활성화..."
source venv/bin/activate

# pip 업그레이드
echo ""
echo "5. pip 업그레이드..."
pip install --upgrade pip

# 패키지 설치
echo ""
echo "6. 필요한 패키지 설치 (시간이 걸릴 수 있습니다)..."
pip install -r requirements.txt

echo ""
echo "=== 설정 완료! ==="
echo ""
echo "다음 명령어로 서버를 실행하세요:"
echo "  source venv/bin/activate"
echo "  python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"
echo ""
echo "또는 실행 스크립트 사용:"
echo "  ./run.sh"


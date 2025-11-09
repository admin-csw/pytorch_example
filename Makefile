.PHONY: help setup install install-dev run test clean format lint

help:
	@echo "PyTorch Inference Server - Makefile Commands"
	@echo ""
	@echo "Usage:"
	@echo "  make setup        - 환경 설정 (가상 환경 생성 및 패키지 설치)"
	@echo "  make install      - 프로덕션 패키지 설치"
	@echo "  make install-dev  - 개발 패키지 설치"
	@echo "  make run          - 서버 실행"
	@echo "  make test         - 테스트 실행"
	@echo "  make format       - 코드 포맷팅 (Black)"
	@echo "  make lint         - 코드 린팅 (Pylint)"
	@echo "  make clean        - 캐시 및 임시 파일 정리"
	@echo ""

setup:
	@echo "=== 환경 설정 ==="
	chmod +x setup.sh
	./setup.sh

install:
	@echo "=== 프로덕션 패키지 설치 ==="
	venv/bin/pip install -r requirements.txt

install-dev:
	@echo "=== 개발 패키지 설치 ==="
	venv/bin/pip install -r requirements-dev.txt

run:
	@echo "=== 서버 실행 ==="
	chmod +x run.sh
	./run.sh

test:
	@echo "=== 테스트 실행 ==="
	venv/bin/python test_server.py

format:
	@echo "=== 코드 포맷팅 ==="
	venv/bin/black app/ test_server.py

lint:
	@echo "=== 코드 린팅 ==="
	venv/bin/pylint app/

clean:
	@echo "=== 캐시 및 임시 파일 정리 ==="
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.log" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "정리 완료!"


"""
FastAPI 기반 PyTorch Model Inference 서버
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import logging
import sys

from app.model import ImageClassifier

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# FastAPI 앱 초기화
app = FastAPI(
    title="PyTorch Inference Server",
    description="간단한 PyTorch 모델 추론 서버",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 모델 인스턴스
model: Optional[ImageClassifier] = None


class PredictionResponse(BaseModel):
    """예측 결과 응답 모델"""
    success: bool
    predictions: Optional[List[dict]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """헬스 체크 응답 모델"""
    status: str
    model_loaded: bool
    device: str


@app.on_event("startup")
async def startup_event():
    """서버 시작 시 모델 로드"""
    global model
    try:
        logger.info("Loading PyTorch model...")
        model = ImageClassifier()
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """서버 종료 시 리소스 정리"""
    logger.info("Shutting down server...")


@app.get("/", response_model=dict)
async def root():
    """루트 엔드포인트"""
    return {
        "message": "PyTorch Inference Server",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """헬스 체크 엔드포인트"""
    import torch
    
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        device=str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="분류할 이미지 파일"),
    top_k: int = 5
):
    """
    이미지 분류 예측 수행
    
    Args:
        file: 업로드된 이미지 파일
        top_k: 반환할 상위 예측 개수
        
    Returns:
        예측 결과
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # 파일 타입 확인
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image."
        )
    
    try:
        # 이미지 읽기
        image_bytes = await file.read()
        
        # 예측 수행
        logger.info(f"Processing image: {file.filename}")
        result = model.predict(image_bytes, top_k=top_k)
        
        if result["success"]:
            logger.info(f"Prediction successful for {file.filename}")
            return PredictionResponse(**result)
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Prediction failed"))
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def model_info():
    """모델 정보 반환"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": "ResNet18",
        "num_classes": len(model.class_labels),
        "device": str(model.device),
        "input_size": "224x224",
        "pretrained": True
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


"""
FastAPI 기반 PyTorch Model Inference 서버
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import logging
import sys
import os

from app.model import ImageClassifier
from app.recommendation_model import RecommenderSystem
from app.book_club_recommender import BookClubRecommender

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

# 정적 파일 제공 (static 디렉토리)
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    logger.info(f"Static files mounted from: {static_dir}")

# 전역 모델 인스턴스
model: Optional[ImageClassifier] = None
recommender: Optional[RecommenderSystem] = None
book_club_recommender: Optional[BookClubRecommender] = None


class PredictionResponse(BaseModel):
    """예측 결과 응답 모델"""
    success: bool
    predictions: Optional[List[dict]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """헬스 체크 응답 모델"""
    status: str
    model_loaded: bool
    recommender_loaded: bool
    device: str


class RecommendationRequest(BaseModel):
    """추천 요청 모델"""
    user_history: List[int] = Field(..., description="사용자가 상호작용한 아이템 ID 리스트")
    top_k: int = Field(10, description="추천할 아이템 수", ge=1, le=100)
    exclude_history: bool = Field(True, description="이미 본 아이템 제외 여부")


class SimilarItemsRequest(BaseModel):
    """유사 아이템 요청 모델"""
    item_id: int = Field(..., description="기준 아이템 ID", ge=0)
    top_k: int = Field(10, description="유사한 아이템 수", ge=1, le=100)


class BookClubMemberRecommendRequest(BaseModel):
    """독서 모임 회원 추천 요청"""
    member_id: int = Field(..., description="회원 ID", ge=0)
    reading_history: List[int] = Field(..., description="읽은 책 ID 리스트")
    ratings: Optional[Dict[int, float]] = Field(None, description="책 평점 (1-5점)")
    wishlist: Optional[List[int]] = Field(None, description="읽고 싶은 책 ID 리스트")
    top_k: int = Field(10, description="추천할 책 수", ge=1, le=50)


class BookClubGroupRecommendRequest(BaseModel):
    """독서 모임 그룹 추천 요청"""
    members_data: List[Dict] = Field(..., description="회원들의 데이터")
    club_history: Optional[List[int]] = Field(None, description="모임에서 함께 읽은 책들")
    top_k: int = Field(10, description="추천할 책 수", ge=1, le=50)
    aggregation_method: str = Field("average", description="집계 방법 (average/least_misery/approval_voting)")


@app.on_event("startup")
async def startup_event():
    """서버 시작 시 모델 로드"""
    global model, recommender, book_club_recommender
    try:
        logger.info("Loading PyTorch model...")
        model = ImageClassifier()
        logger.info("Image classifier loaded successfully!")

        # 추천 모델 로드 (선택적)
        try:
            logger.info("Loading recommendation model...")
            import os
            model_path = "saved_models/recommender_vae.pth"

            if os.path.exists(model_path):
                recommender = RecommenderSystem(num_items=500, num_users=1000)
                recommender.load_weights(model_path)
                logger.info("Recommender system loaded successfully!")
            else:
                logger.warning(f"Recommender model not found at {model_path}. Initialize without weights.")
                recommender = RecommenderSystem(num_items=500, num_users=1000)
        except Exception as e:
            logger.error(f"Failed to load recommender: {str(e)}")
            recommender = None

        # 독서 모임 추천 모델 로드 (선택적)
        try:
            logger.info("Loading book club recommender...")
            import os
            book_club_model_path = "saved_models/book_club_recommender.pth"

            if os.path.exists(book_club_model_path):
                book_club_recommender = BookClubRecommender(num_books=300, num_members=100)
                book_club_recommender.load_weights(book_club_model_path)
                logger.info("Book club recommender loaded successfully!")
            else:
                logger.warning(f"Book club model not found at {book_club_model_path}. Initialize without weights.")
                book_club_recommender = BookClubRecommender(num_books=300, num_members=100)
        except Exception as e:
            logger.error(f"Failed to load book club recommender: {str(e)}")
            book_club_recommender = None

    except Exception as e:
        logger.error(f"Failed to load models: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """서버 종료 시 리소스 정리"""
    logger.info("Shutting down server...")


@app.get("/")
async def root():
    """루트 엔드포인트 - 웹 UI 제공"""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    else:
        return {
            "message": "PyTorch Inference Server",
            "version": "1.0.0",
            "note": "Web UI not found. Access API docs at /docs"
        }


@app.get("/api", response_model=dict)
async def api_info():
    """API 정보 엔드포인트"""
    return {
        "message": "PyTorch Inference Server",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "recommend": "/recommend",
            "similar_items": "/similar_items",
            "book_club/recommend_member": "/book_club/recommend_member",
            "book_club/recommend_group": "/book_club/recommend_group",
            "model_info": "/model/info",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """헬스 체크 엔드포인트"""
    import torch

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "recommender_loaded": recommender is not None,
        "book_club_recommender_loaded": book_club_recommender is not None,
        "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    }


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
    info = {}

    if model is not None:
        info["image_classifier"] = {
            "model_type": "ResNet18",
            "num_classes": len(model.class_labels),
            "device": str(model.device),
            "input_size": "224x224",
            "pretrained": True
        }

    if recommender is not None:
        info["recommender"] = {
            "model_type": "MultiVAE",
            "num_items": recommender.num_items,
            "num_users": recommender.num_users,
            "device": str(recommender.device),
            "latent_dim": recommender.model.latent_dim
        }

    if book_club_recommender is not None:
        info["book_club_recommender"] = {
            "model_type": "MultiVAE (Book Club Edition)",
            "num_books": book_club_recommender.num_books,
            "num_members": book_club_recommender.num_members,
            "device": str(book_club_recommender.device),
            "latent_dim": book_club_recommender.model.latent_dim,
            "features": ["individual_recommendations", "group_recommendations", "preference_analysis"]
        }

    if not info:
        raise HTTPException(status_code=503, detail="No models loaded")

    return info


@app.post("/recommend")
async def recommend_items(request: RecommendationRequest):
    """
    사용자 히스토리 기반 아이템 추천

    Args:
        request: 추천 요청 (사용자 히스토리, top_k 등)

    Returns:
        추천 아이템 리스트
    """
    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender system not loaded. Please train the model first."
        )

    try:
        recommendations = recommender.recommend(
            user_history=request.user_history,
            top_k=request.top_k,
            exclude_history=request.exclude_history
        )

        return {
            "success": True,
            "user_history_size": len(request.user_history),
            "recommendations": recommendations
        }

    except Exception as e:
        logger.error(f"Error during recommendation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/similar_items")
async def get_similar_items(request: SimilarItemsRequest):
    """
    특정 아이템과 유사한 아이템 찾기

    Args:
        request: 유사 아이템 요청 (아이템 ID, top_k)

    Returns:
        유사 아이템 리스트
    """
    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender system not loaded. Please train the model first."
        )

    try:
        similar_items = recommender.get_similar_items(
            item_id=request.item_id,
            top_k=request.top_k
        )

        return {
            "success": True,
            "query_item_id": request.item_id,
            "similar_items": similar_items
        }

    except Exception as e:
        logger.error(f"Error finding similar items: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/book_club/recommend_member")
async def recommend_books_for_member(request: BookClubMemberRecommendRequest):
    """
    독서 모임 회원을 위한 개인화된 책 추천

    Args:
        request: 회원 추천 요청 (독서 히스토리, 평점, 위시리스트 등)

    Returns:
        개인 맞춤 책 추천 리스트
    """
    if book_club_recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Book club recommender not loaded. Please train the model first."
        )

    try:
        recommendations = book_club_recommender.recommend_for_member(
            member_id=request.member_id,
            reading_history=request.reading_history,
            ratings=request.ratings,
            wishlist=request.wishlist,
            top_k=request.top_k,
            exclude_history=True
        )

        # 회원 선호도 분석
        preferences = book_club_recommender.analyze_member_preferences(
            member_id=request.member_id,
            reading_history=request.reading_history,
            ratings=request.ratings
        )

        return {
            "success": True,
            "member_id": request.member_id,
            "reading_history_size": len(request.reading_history),
            "preferences": preferences,
            "recommendations": recommendations
        }

    except Exception as e:
        logger.error(f"Error during member recommendation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/book_club/recommend_group")
async def recommend_books_for_club(request: BookClubGroupRecommendRequest):
    """
    독서 모임 전체를 위한 그룹 추천

    여러 회원의 선호도를 종합하여 다음 독서 모임에서 읽을 책 추천

    Args:
        request: 그룹 추천 요청 (회원들 데이터, 집계 방법 등)

    Returns:
        그룹 추천 책 리스트 (회원별 예상 만족도 포함)
    """
    if book_club_recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Book club recommender not loaded. Please train the model first."
        )

    # 집계 방법 검증
    valid_methods = ["average", "least_misery", "approval_voting"]
    if request.aggregation_method not in valid_methods:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid aggregation method. Must be one of: {valid_methods}"
        )

    try:
        recommendations = book_club_recommender.recommend_for_club(
            members_data=request.members_data,
            club_history=request.club_history,
            top_k=request.top_k,
            aggregation_method=request.aggregation_method
        )

        return {
            "success": True,
            "num_members": len(request.members_data),
            "aggregation_method": request.aggregation_method,
            "club_history_size": len(request.club_history) if request.club_history else 0,
            "recommendations": recommendations
        }

    except Exception as e:
        logger.error(f"Error during group recommendation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/book_club/book/{book_id}")
async def get_book_info(book_id: int):
    """
    책 정보 조회

    Args:
        book_id: 책 ID

    Returns:
        책 메타데이터
    """
    if book_club_recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Book club recommender not loaded"
        )

    book_info = book_club_recommender.get_book_info(book_id)

    if book_info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Book with ID {book_id} not found"
        )

    return {
        "success": True,
        "book": book_info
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


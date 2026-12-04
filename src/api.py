import os
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.inference import get_inference_service, SUPPORTED_DATASETS
from src.models.registry import list_models, get_tree_models

# Initialize logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("clinicalmind-api")

app = FastAPI(
    title="ClinicalMind API",
    description="Multi-disease clinical risk prediction & healthcare intelligence backend",
    version="1.0.0",
)

# CORS configuration
# Allows requests from local development and deployed Render frontends
allowed_origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    model_name: str = Field(
        default="best_classical",
        description="Registered model name (e.g., 'best_classical', 'logistic_regression', 'gradient_boosting', 'naive_bayes', 'xgboost')",
    )
    dataset_name: str = Field(
        default="uci_heart_disease",
        description="Target dataset context",
    )
    features: Dict[str, Any] = Field(
        ...,
        description="Dictionary of input feature values or symptoms",
    )


class TopFeatureItem(BaseModel):
    feature: str
    importance: float


class PredictionResponse(BaseModel):
    model_name: str
    model_used: str
    dataset_name: str
    prediction: Any
    probabilities: Optional[Dict[str, float]] = None
    confidence: Optional[float] = None
    top_features: List[TopFeatureItem] = Field(default_factory=list)
    status: str = "success"


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "ClinicalMind API",
        "status": "healthy",
        "version": "1.0.0",
        "docs_url": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok", "ready": True}


@app.get("/api/models", tags=["Models"])
def list_available_models():
    service = get_inference_service()
    overview = service.get_datasets_overview()
    best_by_dataset = {
        item["name"]: item["best_saved_model"]
        for item in overview
    }
    return {
        "available_models": ["best_classical"] + list_models(),
        "tree_based_models": get_tree_models(),
        "supported_datasets": SUPPORTED_DATASETS,
        "best_saved_models": best_by_dataset,
    }


@app.get("/api/datasets", tags=["Datasets"])
def list_datasets():
    service = get_inference_service()
    return {"datasets": service.get_datasets_overview()}


@app.get("/api/metrics", tags=["Metrics"])
def get_metrics():
    service = get_inference_service()
    return service.get_all_metrics()


@app.post("/api/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: PredictionRequest):
    service = get_inference_service()
    try:
        result = service.predict(
            dataset_name=request.dataset_name,
            model_name=request.model_name,
            features=request.features,
        )
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(exc)}",
        )


# Optionally serve built frontend if present (e.g. production single-service deploy)
_frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/app", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.api:app", host="0.0.0.0", port=port, reload=True)

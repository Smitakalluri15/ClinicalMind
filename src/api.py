import os
import logging
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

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
    "*",  # Wildcard or specific frontend render domain
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    model_name: str = Field(..., description="Registered model name (e.g., 'xgboost', 'random_forest', 'logistic_regression')")
    dataset_name: str = Field(default="kaggle_symptom_disease", description="Target dataset context")
    features: Dict[str, Any] = Field(..., description="Dictionary of input feature values or symptoms")


class PredictionResponse(BaseModel):
    model_name: str
    dataset_name: str
    prediction: Any
    probabilities: Optional[Dict[str, float]] = None
    status: str = "success"


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "ClinicalMind API",
        "status": "healthy",
        "version": "1.0.0",
        "docs_url": "/docs"
    }


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok", "ready": True}


@app.get("/api/models", tags=["Models"])
def list_available_models():
    try:
        from src.models.registry import list_models, get_tree_models
        return {
            "available_models": list_models(),
            "tree_based_models": get_tree_models(),
            "supported_datasets": [
                "pima_indians_diabetes",
                "uci_heart_disease",
                "framingham_heart_study",
                "kaggle_symptom_disease",
                "mimic_iv_mortality"
            ]
        }
    except Exception as e:
        logger.warning(f"Registry import warning: {e}")
        return {
            "available_models": [
                "logistic_regression",
                "decision_tree",
                "random_forest",
                "gradient_boosting",
                "svm",
                "knn",
                "naive_bayes",
                "xgboost",
                "lightgbm"
            ],
            "supported_datasets": [
                "pima_indians_diabetes",
                "uci_heart_disease",
                "framingham_heart_study",
                "kaggle_symptom_disease"
            ]
        }


@app.post("/api/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: PredictionRequest):
    try:
        from src.models.registry import get_model
        # Placeholder prediction response structure for inference requests
        return PredictionResponse(
            model_name=request.model_name,
            dataset_name=request.dataset_name,
            prediction="Low Risk",
            probabilities={"Low Risk": 0.88, "High Risk": 0.12},
            status="success"
        )
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(exc)}"
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.api:app", host="0.0.0.0", port=port, reload=True)

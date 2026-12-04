import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from config.config import load_datasets_config
from src.data.loaders import DatasetLoader
from src.models.base import ClinicalBaseModel
from src.models.registry import MODEL_REGISTRY, get_model, get_tree_models, list_models
from src.training.trainer import load_dataset_splits
from src.utils.logger import get_logger

logger = get_logger()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = DATA_PROCESSED_DIR / "models"
PIPELINES_DIR = DATA_PROCESSED_DIR / "pipelines"
RESULTS_DIR = DATA_PROCESSED_DIR / "results"
SPLITS_DIR = DATA_PROCESSED_DIR / "splits"
CONFIG_DIR = PROJECT_ROOT / "config"

SUPPORTED_DATASETS = [
    "uci_heart_disease",
    "pima_indians_diabetes",
    "framingham_heart_study",
    "kaggle_symptom_disease",
]

CLASS_WRAPPER_TO_KEY = {
    "ClinicalLogisticRegression": "logistic_regression",
    "ClinicalDecisionTree": "decision_tree",
    "ClinicalRandomForest": "random_forest",
    "ClinicalGradientBoosting": "gradient_boosting",
    "ClinicalSVM": "svm",
    "ClinicalKNN": "knn",
    "ClinicalNaiveBayes": "naive_bayes",
    "ClinicalXGBoost": "xgboost",
    "ClinicalLightGBM": "lightgbm",
}

PIMA_IMPOSSIBLE_ZERO_COLS = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}

DATASET_FIELD_SPECS: Dict[str, List[Dict[str, Any]]] = {
    "uci_heart_disease": [
        {"name": "age", "label": "Age", "type": "number", "unit": "years", "min": 18, "max": 110, "step": 1, "default": 54},
        {"name": "sex", "label": "Sex", "type": "select", "options": [{"value": 1, "label": "Male (1)"}, {"value": 0, "label": "Female (0)"}], "default": 1},
        {"name": "cp", "label": "Chest Pain Type", "type": "select", "options": [{"value": 1, "label": "Typical Angina (1)"}, {"value": 2, "label": "Atypical Angina (2)"}, {"value": 3, "label": "Non-Anginal Pain (3)"}, {"value": 4, "label": "Asymptomatic (4)"}], "default": 4},
        {"name": "trestbps", "label": "Resting Blood Pressure", "type": "number", "unit": "mm Hg", "min": 70, "max": 240, "step": 1, "default": 130},
        {"name": "chol", "label": "Serum Cholesterol", "type": "number", "unit": "mg/dL", "min": 100, "max": 600, "step": 1, "default": 246},
        {"name": "fbs", "label": "Fasting Blood Sugar > 120 mg/dL", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "restecg", "label": "Resting ECG", "type": "select", "options": [{"value": 0, "label": "Normal (0)"}, {"value": 1, "label": "ST-T Abnormality (1)"}, {"value": 2, "label": "LV Hypertrophy (2)"}], "default": 0},
        {"name": "thalach", "label": "Max Heart Rate Achieved", "type": "number", "unit": "bpm", "min": 60, "max": 220, "step": 1, "default": 150},
        {"name": "exang", "label": "Exercise Induced Angina", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "oldpeak", "label": "ST Depression (Oldpeak)", "type": "number", "unit": "mm", "min": 0.0, "max": 7.0, "step": 0.1, "default": 1.0},
        {"name": "slope", "label": "Peak Exercise ST Slope", "type": "select", "options": [{"value": 1, "label": "Upsloping (1)"}, {"value": 2, "label": "Flat (2)"}, {"value": 3, "label": "Downsloping (3)"}], "default": 2},
        {"name": "ca", "label": "Major Vessels Colored (0-3)", "type": "select", "options": [{"value": 0, "label": "0"}, {"value": 1, "label": "1"}, {"value": 2, "label": "2"}, {"value": 3, "label": "3"}], "default": 0},
        {"name": "thal", "label": "Thalassemia", "type": "select", "options": [{"value": 3, "label": "Normal (3)"}, {"value": 6, "label": "Fixed Defect (6)"}, {"value": 7, "label": "Reversible Defect (7)"}], "default": 3},
    ],
    "pima_indians_diabetes": [
        {"name": "Pregnancies", "label": "Pregnancies", "type": "number", "unit": "count", "min": 0, "max": 20, "step": 1, "default": 2},
        {"name": "Glucose", "label": "Plasma Glucose (2h)", "type": "number", "unit": "mg/dL", "min": 40, "max": 300, "step": 1, "default": 120},
        {"name": "BloodPressure", "label": "Diastolic Blood Pressure", "type": "number", "unit": "mm Hg", "min": 30, "max": 160, "step": 1, "default": 72},
        {"name": "SkinThickness", "label": "Triceps Skin Fold Thickness", "type": "number", "unit": "mm", "min": 5, "max": 100, "step": 1, "default": 29},
        {"name": "Insulin", "label": "2-Hour Serum Insulin", "type": "number", "unit": "mu U/mL", "min": 10, "max": 900, "step": 1, "default": 125},
        {"name": "BMI", "label": "Body Mass Index", "type": "number", "unit": "kg/m^2", "min": 12.0, "max": 70.0, "step": 0.1, "default": 32.0},
        {"name": "DiabetesPedigreeFunction", "label": "Diabetes Pedigree Function", "type": "number", "unit": "score", "min": 0.05, "max": 2.5, "step": 0.01, "default": 0.47},
        {"name": "Age", "label": "Age", "type": "number", "unit": "years", "min": 18, "max": 100, "step": 1, "default": 33},
    ],
    "framingham_heart_study": [
        {"name": "male", "label": "Sex", "type": "select", "options": [{"value": 1, "label": "Male (1)"}, {"value": 0, "label": "Female (0)"}], "default": 1},
        {"name": "age", "label": "Age", "type": "number", "unit": "years", "min": 20, "max": 100, "step": 1, "default": 49},
        {"name": "education", "label": "Education Level", "type": "select", "options": [{"value": 1, "label": "Some High School (1)"}, {"value": 2, "label": "High School / GED (2)"}, {"value": 3, "label": "Some College (3)"}, {"value": 4, "label": "College Degree (4)"}], "default": 2},
        {"name": "currentSmoker", "label": "Current Smoker", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "cigsPerDay", "label": "Cigarettes Per Day", "type": "number", "unit": "cigs/day", "min": 0, "max": 80, "step": 1, "default": 0},
        {"name": "BPMeds", "label": "On Blood Pressure Meds", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "prevalentStroke", "label": "Prevalent Stroke", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "prevalentHyp", "label": "Prevalent Hypertension", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "diabetes", "label": "Diabetes", "type": "select", "options": [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}], "default": 0},
        {"name": "totChol", "label": "Total Cholesterol", "type": "number", "unit": "mg/dL", "min": 100, "max": 600, "step": 1, "default": 234},
        {"name": "sysBP", "label": "Systolic BP", "type": "number", "unit": "mm Hg", "min": 80, "max": 260, "step": 1, "default": 130},
        {"name": "diaBP", "label": "Diastolic BP", "type": "number", "unit": "mm Hg", "min": 45, "max": 160, "step": 1, "default": 82},
        {"name": "BMI", "label": "Body Mass Index", "type": "number", "unit": "kg/m^2", "min": 12.0, "max": 60.0, "step": 0.1, "default": 25.4},
        {"name": "heartRate", "label": "Heart Rate", "type": "number", "unit": "bpm", "min": 40, "max": 180, "step": 1, "default": 75},
        {"name": "glucose", "label": "Fasting Glucose", "type": "number", "unit": "mg/dL", "min": 40, "max": 400, "step": 1, "default": 78},
    ],
}


def _clean_feature_name(name: str) -> str:
    for prefix in ("cont_scale__", "bin_pass__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


class ClinicalInferenceService:
    """Loads saved ClinicalMind pipelines & models and serves real predictions and metrics."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        pipelines_dir: Path = PIPELINES_DIR,
        results_dir: Path = RESULTS_DIR,
        splits_dir: Path = SPLITS_DIR,
        config_dir: Path = CONFIG_DIR,
    ) -> None:
        self.models_dir = models_dir
        self.pipelines_dir = pipelines_dir
        self.results_dir = results_dir
        self.splits_dir = splits_dir
        self.config_dir = config_dir

        self._pipelines: Dict[str, Any] = {}
        self._models: Dict[Tuple[str, str], Tuple[ClinicalBaseModel, str]] = {}
        self._symptom_classes: Optional[List[str]] = None

    def validate_dataset(self, dataset_name: str) -> None:
        if dataset_name not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset '{dataset_name}'. Supported datasets: {SUPPORTED_DATASETS}"
            )

    def get_pipeline(self, dataset_name: str):
        self.validate_dataset(dataset_name)
        if dataset_name not in self._pipelines:
            pipe_path = self.pipelines_dir / f"{dataset_name}_pipeline.joblib"
            if not pipe_path.exists():
                raise FileNotFoundError(f"Saved preprocessing pipeline not found: {pipe_path}")
            self._pipelines[dataset_name] = joblib.load(pipe_path)
        return self._pipelines[dataset_name]

    def get_raw_feature_names(self, dataset_name: str) -> List[str]:
        pipe = self.get_pipeline(dataset_name)
        imputer = pipe.named_steps.get("imputer")
        cols = getattr(imputer, "all_columns_", None)
        if cols:
            return list(cols)
        return [spec["name"] for spec in DATASET_FIELD_SPECS.get(dataset_name, [])]

    def get_symptom_classes(self) -> List[str]:
        if self._symptom_classes is None:
            classes_path = self.models_dir / "kaggle_symptom_disease_classes.json"
            if classes_path.exists():
                with open(classes_path, "r", encoding="utf-8") as f:
                    self._symptom_classes = json.load(f)
            else:
                raw_csv = PROJECT_ROOT / "data" / "raw" / "kaggle_symptom_disease" / "dataset.csv"
                if raw_csv.exists():
                    _, _, _, meta = DatasetLoader().load_symptom_disease(str(raw_csv))
                    self._symptom_classes = list(meta["label_encoder"].classes_)
                else:
                    self._symptom_classes = [f"Class {i}" for i in range(41)]
        return self._symptom_classes

    def _load_best_classical(self, dataset_name: str) -> Tuple[ClinicalBaseModel, str]:
        best_path = self.models_dir / f"{dataset_name}_best_classical.joblib"
        if best_path.exists():
            model = joblib.load(best_path)
            model_key = CLASS_WRAPPER_TO_KEY.get(type(model).__name__, "best_classical")
            return model, model_key

        # Fallback: determine best model from results CSV and fit from training data
        metrics_rows = self._read_dataset_metrics(dataset_name)
        if not metrics_rows:
            raise FileNotFoundError(f"Saved model not found: {best_path}")
        best_key = max(metrics_rows, key=lambda r: r.get("auc", 0.0))["model"]
        X_train, y_train = self._load_training_data_for_fit(dataset_name)
        model = get_model(best_key, dataset_name)
        model.fit(X_train, y_train)
        return model, best_key

    def _load_training_data_for_fit(self, dataset_name: str) -> Tuple[pd.DataFrame, pd.Series]:
        meta_path = self.splits_dir / f"{dataset_name}_splits_metadata.json"
        if meta_path.exists():
            X_train, _, _, y_train, _, _ = load_dataset_splits(self.splits_dir, dataset_name)
            return X_train, y_train

        if dataset_name == "pima_indians_diabetes":
            raw_csv = PROJECT_ROOT / "data" / "raw" / "pima_indians_diabetes" / "diabetes.csv"
            X, y, _, _ = DatasetLoader().load_pima_diabetes(str(raw_csv))
            pipe = self.get_pipeline(dataset_name)
            return pipe.transform(X), y

        raise FileNotFoundError(f"Training splits not available to fit model for {dataset_name}")

    def get_model(self, dataset_name: str, model_name: str) -> Tuple[ClinicalBaseModel, str]:
        self.validate_dataset(dataset_name)
        requested = (model_name or "best_classical").strip().lower()

        cache_key = (dataset_name, requested)
        if cache_key in self._models:
            return self._models[cache_key]

        best_model, best_key = self._load_best_classical(dataset_name)
        if requested in ("best_classical", "best", "auto", best_key):
            self._models[cache_key] = (best_model, best_key)
            return best_model, best_key

        if requested not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{model_name}'. Available models: {['best_classical'] + list_models()}"
            )

        specific_path = self.models_dir / f"{dataset_name}_{requested}.joblib"
        if specific_path.exists():
            model = joblib.load(specific_path)
            self._models[cache_key] = (model, requested)
            return model, requested

        # Fit requested registered model cleanly using cached splits/pipeline and tuned params if available
        logger.info(f"Fitting '{requested}' on '{dataset_name}' for API inference...")
        X_train, y_train = self._load_training_data_for_fit(dataset_name)
        kwargs: Dict[str, Any] = {}
        best_params_file = self.config_dir / f"best_params_{dataset_name}.json"
        if best_params_file.exists():
            with open(best_params_file, "r", encoding="utf-8") as f:
                params_map = json.load(f)
            if requested in params_map and isinstance(params_map[requested], dict):
                kwargs = params_map[requested]

        model = get_model(requested, dataset_name, **kwargs)
        model.fit(X_train, y_train)
        self._models[cache_key] = (model, requested)
        return model, requested

    def prepare_input_dataframe(self, dataset_name: str, features: Dict[str, Any]) -> pd.DataFrame:
        expected_cols = self.get_raw_feature_names(dataset_name)

        if dataset_name == "kaggle_symptom_disease":
            row = {col: 0 for col in expected_cols}
            # Allow {"symptoms": ["itching", "skin_rash"]} shorthand in addition to {symptom: 1}
            symptom_list = features.get("symptoms")
            if isinstance(symptom_list, list):
                for s in symptom_list:
                    key = str(s).strip()
                    if key in row:
                        row[key] = 1
            for k, v in features.items():
                if k == "symptoms":
                    continue
                if k in row:
                    row[k] = 1 if bool(v) and str(v).strip().lower() not in ("0", "false", "no", "") else 0
            return pd.DataFrame([row], columns=expected_cols)

        row: Dict[str, Any] = {col: np.nan for col in expected_cols}
        for col in expected_cols:
            if col in features and features[col] is not None and features[col] != "":
                try:
                    val = float(features[col])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Feature '{col}' must be numeric, got {features[col]!r}") from exc
                if dataset_name == "pima_indians_diabetes" and col in PIMA_IMPOSSIBLE_ZERO_COLS and val == 0.0:
                    val = np.nan
                row[col] = val

        return pd.DataFrame([row], columns=expected_cols)

    def _extract_top_features(
        self,
        dataset_name: str,
        model: ClinicalBaseModel,
        raw_features: Dict[str, Any],
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        if dataset_name == "kaggle_symptom_disease":
            active = []
            symptom_list = raw_features.get("symptoms")
            if isinstance(symptom_list, list):
                active.extend(str(s) for s in symptom_list)
            for k, v in raw_features.items():
                if k != "symptoms" and bool(v) and str(v).strip().lower() not in ("0", "false", "no", ""):
                    if k not in active:
                        active.append(k)
            return [{"feature": s, "importance": 1.0} for s in active[:limit]]

        try:
            imp = model.get_feature_importances()
        except Exception:
            imp = None

        if imp is None or len(imp) == 0:
            return []

        top = imp.abs().sort_values(ascending=False).head(limit)
        return [
            {"feature": _clean_feature_name(str(name)), "importance": round(float(val), 4)}
            for name, val in top.items()
        ]

    def predict(self, dataset_name: str, model_name: str, features: Dict[str, Any]) -> Dict[str, Any]:
        pipe = self.get_pipeline(dataset_name)
        model, model_used = self.get_model(dataset_name, model_name)
        raw_df = self.prepare_input_dataframe(dataset_name, features)
        X_transformed = pipe.transform(raw_df)

        raw_pred = model.predict(X_transformed)[0]
        raw_probs = model.predict_proba(X_transformed)[0]

        if dataset_name == "kaggle_symptom_disease":
            classes = self.get_symptom_classes()
            pred_idx = int(raw_pred)
            prediction_label = classes[pred_idx] if 0 <= pred_idx < len(classes) else str(pred_idx)
            indexed_probs = sorted(
                ((classes[i] if i < len(classes) else str(i), float(p)) for i, p in enumerate(raw_probs)),
                key=lambda item: item[1],
                reverse=True,
            )
            probabilities = {label: round(prob, 4) for label, prob in indexed_probs[:5]}
            confidence = round(float(raw_probs[pred_idx]), 4) if 0 <= pred_idx < len(raw_probs) else round(indexed_probs[0][1], 4)
        else:
            pred_int = int(raw_pred)
            prediction_label = "High Risk" if pred_int == 1 else "Low Risk"
            p0 = float(raw_probs[0]) if len(raw_probs) > 0 else (1.0 if pred_int == 0 else 0.0)
            p1 = float(raw_probs[1]) if len(raw_probs) > 1 else (1.0 - p0)
            probabilities = {"Low Risk": round(p0, 4), "High Risk": round(p1, 4)}
            confidence = round(max(p0, p1), 4)

        top_features = self._extract_top_features(dataset_name, model, features)
        return {
            "model_name": model_name,
            "model_used": model_used,
            "dataset_name": dataset_name,
            "prediction": prediction_label,
            "probabilities": probabilities,
            "confidence": confidence,
            "top_features": top_features,
            "status": "success",
        }

    def get_datasets_overview(self) -> List[Dict[str, Any]]:
        configs = {cfg.name: cfg for cfg in load_datasets_config(self.config_dir / "datasets.yaml")}
        overview: List[Dict[str, Any]] = []
        for ds in SUPPORTED_DATASETS:
            cfg = configs.get(ds)
            best_path = self.models_dir / f"{ds}_best_classical.joblib"
            best_key = None
            if best_path.exists():
                try:
                    m = joblib.load(best_path)
                    best_key = CLASS_WRAPPER_TO_KEY.get(type(m).__name__, "best_classical")
                except Exception:
                    best_key = "best_classical"

            raw_cols = self.get_raw_feature_names(ds)
            if ds == "kaggle_symptom_disease":
                fields = []
                symptoms = raw_cols
            else:
                fields = DATASET_FIELD_SPECS.get(ds, [{"name": c, "label": c, "type": "number"} for c in raw_cols])
                symptoms = []

            metrics_rows = self._read_dataset_metrics(ds)
            best_metrics = max(metrics_rows, key=lambda r: r.get("auc", 0.0)) if metrics_rows else None
            if best_key is None and best_metrics is not None:
                best_key = best_metrics["model"]

            overview.append({
                "name": ds,
                "task_type": cfg.task_type if cfg else ("multiclass" if ds == "kaggle_symptom_disease" else "binary"),
                "description": cfg.description if cfg else "",
                "n_rows": cfg.n_rows if cfg else None,
                "n_features": len(raw_cols),
                "target_column": cfg.target_column if cfg else None,
                "best_saved_model": best_key,
                "best_metrics": best_metrics,
                "fields": fields,
                "symptoms": symptoms,
            })
        return overview

    def _read_dataset_metrics(self, dataset_name: str) -> List[Dict[str, Any]]:
        csv_path = self.results_dir / f"{dataset_name}_phase2_final.csv"
        if not csv_path.exists():
            return []
        df = pd.read_csv(csv_path)
        rows = []
        for _, row in df.iterrows():
            rows.append({
                "model": str(row["model"]),
                "auc": round(float(row["auc"]), 4),
                "f1_macro": round(float(row["f1_macro"]), 4),
                "mcc": round(float(row["mcc"]), 4),
                "precision": round(float(row["precision"]), 4),
                "recall": round(float(row["recall"]), 4),
                "avg_precision": round(float(row["avg_precision"]), 4),
                "fit_time": round(float(row["fit_time"]), 4),
                "is_tuned": bool(row["is_tuned"]),
            })
        return rows

    def get_all_metrics(self) -> Dict[str, Any]:
        phase2_by_dataset = {ds: self._read_dataset_metrics(ds) for ds in SUPPORTED_DATASETS}

        ensemble_summary = []
        ens_csv = self.results_dir / "phase5_ensemble_summary.csv"
        if ens_csv.exists():
            df_ens = pd.read_csv(ens_csv)
            ensemble_summary = df_ens.to_dict(orient="records")

        summary_json = {}
        summary_path = self.results_dir / "phase2_summary.json"
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary_json = json.load(f)

        return {
            "phase2_by_dataset": phase2_by_dataset,
            "phase2_summary": summary_json,
            "phase5_ensemble_summary": ensemble_summary,
        }


_service_instance: Optional[ClinicalInferenceService] = None


def get_inference_service() -> ClinicalInferenceService:
    global _service_instance
    if _service_instance is None:
        _service_instance = ClinicalInferenceService()
    return _service_instance

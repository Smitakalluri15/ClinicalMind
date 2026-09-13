import os
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import mlflow

from src.models.registry import get_model, list_models, get_tree_models
from src.models.classical import ClinicalXGBoost
from src.training.trainer import ClassicalTrainer

# Set MLflow environment variable to avoid local filesystem store warnings
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

# Map requested model names to registry keys
MODEL_KEY_MAP = {
    'LogisticRegression': 'logistic_regression',
    'DecisionTree': 'decision_tree',
    'RandomForest': 'random_forest',
    'SVM': 'svm',
    'KNN': 'knn',
    'NaiveBayes': 'naive_bayes',
    'XGBoost': 'xgboost',
    'LightGBM': 'lightgbm'
}


@pytest.fixture(scope="session")
def kaggle_data():
    """Session-scoped fixture to load the Kaggle symptom-disease dataset."""
    from src.data.loaders import DatasetLoader
    loader = DatasetLoader()
    raw_path = Path("data/raw/kaggle_symptom_disease/dataset.csv")
    X, y, features, meta = loader.load_symptom_disease(str(raw_path))
    return X, y, features, meta


def test_all_models_fit_predict(pima_data):
    X, y, features, meta = pima_data
    # Impute missing values since raw loader replaces 0s with NaNs
    X_imputed = X.fillna(X.mean())
    X_train, X_val, y_train, y_val = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Use first 200 rows only for speed
    X_train_small = X_train.iloc[:200]
    y_train_small = y_train.iloc[:200]
    
    for name, registry_key in MODEL_KEY_MAP.items():
        model = get_model(registry_key, 'pima_indians_diabetes')
        model.fit(X_train_small, y_train_small)
        
        preds = model.predict(X_val)
        proba = model.predict_proba(X_val)
        
        assert preds.shape == (len(X_val),)
        assert proba.shape == (len(X_val), 2)
        assert np.all((preds == 0) | (preds == 1))


def test_feature_importances_available_for_tree_models(pima_data):
    X, y, features, meta = pima_data
    X_imputed = X.fillna(X.mean())
    X_train, X_val, y_train, y_val = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_small = X_train.iloc[:200]
    y_train_small = y_train.iloc[:200]
    
    # Assert get_feature_importances() returns pd.Series for tree models
    for name in ['DecisionTree', 'RandomForest', 'XGBoost', 'LightGBM']:
        registry_key = MODEL_KEY_MAP[name]
        model = get_model(registry_key, 'pima_indians_diabetes')
        model.fit(X_train_small, y_train_small)
        
        fi = model.get_feature_importances()
        assert isinstance(fi, pd.Series)
        assert len(fi) == X_train_small.shape[1]
        
    # Assert get_feature_importances() returns None for SVM, KNN, NaiveBayes
    for name in ['SVM', 'KNN', 'NaiveBayes']:
        registry_key = MODEL_KEY_MAP[name]
        model = get_model(registry_key, 'pima_indians_diabetes')
        model.fit(X_train_small, y_train_small)
        
        fi = model.get_feature_importances()
        assert fi is None


def test_metrics_computation(pima_data):
    X, y, features, meta = pima_data
    X_imputed = X.fillna(X.mean())
    X_train, X_val, y_train, y_val = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit LogisticRegression
    model = get_model('logistic_regression', 'pima_indians_diabetes')
    model.fit(X_train, y_train)
    
    # Evaluate on validation/test set
    metrics = model.evaluate(X_val, y_val)
    
    # Assert all metrics are floats
    for key, val in metrics.items():
        assert isinstance(val, float)
        if key == 'mcc':
            assert -1.0 <= val <= 1.0
        else:
            assert 0.0 <= val <= 1.0
            
    # Assert AUC > 0.5 (better than random on PIMA)
    assert metrics['auc'] > 0.5


def test_model_save_load(pima_data, tmp_path):
    X, y, features, meta = pima_data
    X_imputed = X.fillna(X.mean())
    X_train, X_val, y_train, y_val = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_small = X_train.iloc[:200]
    y_train_small = y_train.iloc[:200]
    
    # Fit XGBoost
    model = get_model('xgboost', 'pima_indians_diabetes')
    model.fit(X_train_small, y_train_small)
    
    preds_before = model.predict(X_val)
    
    # Save to tmp_path
    save_path = tmp_path / "xgboost_model.joblib"
    model.save(str(save_path))
    assert save_path.exists()
    
    # Reload and predict again
    loaded_model = ClinicalXGBoost.load(str(save_path))
    preds_after = loaded_model.predict(X_val)
    
    assert np.allclose(preds_before, preds_after)


def test_mlflow_logging(pima_data, tmp_path):
    X, y, features, meta = pima_data
    X_imputed = X.fillna(X.mean())
    X_train, X_val, y_train, y_val = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    old_uri = mlflow.get_tracking_uri()
    try:
        # Set mlflow tracking to a temp dir
        mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
        
        trainer = ClassicalTrainer(
            dataset_name="pima_indians_diabetes",
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_val,
            y_test=y_val,
            mlflow_experiment_name="Test/ClassicalMLflow"
        )
        
        # Run ClassicalTrainer.fit_single('logistic_regression', log_to_mlflow=True)
        trainer.fit_single('logistic_regression', log_to_mlflow=True)
        
        # Assert run was created
        runs = mlflow.search_runs(experiment_names=["Test/ClassicalMLflow"])
        assert len(runs) == 1
        
        # Assert val_auc (logged as metrics.auc or metrics.val_auc) was logged
        assert 'metrics.auc' in runs.columns or 'metrics.val_auc' in runs.columns
    finally:
        mlflow.set_tracking_uri(old_uri)


def test_kaggle_multiclass(kaggle_data):
    X, y, features, meta = kaggle_data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit XGBoost and LogisticRegression on Kaggle 41-class dataset
    for name in ['xgboost', 'logistic_regression']:
        model = get_model(name, 'kaggle_symptom_disease')
        # Use subset for faster testing on Logistic Regression/XGBoost if necessary
        model.fit(X_train.iloc[:500], y_train.iloc[:500])
        
        preds = model.predict(X_val)
        proba = model.predict_proba(X_val)
        
        # Assert predict_proba shape is (n_samples, 41)
        assert proba.shape == (len(X_val), 41)
        
        # Assert F1-macro > 0.5
        metrics = model.evaluate(X_val, y_val)
        assert metrics['f1_macro'] > 0.5

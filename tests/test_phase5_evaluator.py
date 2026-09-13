import os
import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock
from src.training.phase5_evaluator import Phase5Evaluator


def test_plot_ensemble_calibration_curves(tmp_path):
    """Tests overlay calibration curves plotting."""
    save_path = tmp_path / "calibration.png"
    y_test = np.random.choice([0, 1], size=100)
    
    # Mock probabilities
    ensemble_proba = np.random.uniform(0.1, 0.9, size=(100, 2))
    level0_probas = {
        "XGBoost": np.random.uniform(0.15, 0.85, size=(100, 2)),
        "LightGBM": np.random.uniform(0.2, 0.8, size=(100, 2))
    }
    
    Phase5Evaluator.plot_ensemble_calibration_curves(
        ensemble_proba=ensemble_proba,
        level0_probas=level0_probas,
        y_test=y_test,
        dataset_name="pima_indians_diabetes",
        save_path=str(save_path)
    )
    assert save_path.exists()


def test_apply_calibration_correction():
    """Tests fitting isotonic/sigmoid post-processing calibration corrections."""
    from sklearn.linear_model import LogisticRegression
    X_val = np.random.randn(100, 5)
    y_val = np.random.choice([0, 1], size=100)

    # Use a real simple fitted model
    real_model = LogisticRegression()
    real_model.fit(X_val, y_val)
    
    calibrated_model = Phase5Evaluator.apply_calibration_correction(
        ensemble_model=real_model,
        X_val=X_val,
        y_val=y_val,
        method="isotonic"
    )
    assert calibrated_model is not None


def test_generate_final_comparison_table(tmp_path):
    """Tests pipeline performance comparison table parsing and output checks."""
    save_path = tmp_path / "comparison.png"
    
    all_results = {
        "pima": {
            "logistic_regression": {"auc": 0.781, "f1_macro": 0.72, "mcc": 0.45},
            "xgboost": {"auc": 0.862, "f1_macro": 0.81, "mcc": 0.62},
            "ensemble": {"auc": 0.886, "f1_macro": 0.84, "mcc": 0.68},
            "tuned_ensemble": {"auc": 0.891, "f1_macro": 0.85, "mcc": 0.70}
        },
        "uci_heart": {
            "logistic_regression": {"auc": 0.81, "f1_macro": 0.79, "mcc": 0.58},
            "ensemble": {"auc": 0.91, "f1_macro": 0.88, "mcc": 0.72}
        }
    }
    
    df = Phase5Evaluator.generate_final_comparison_table(
        all_results=all_results,
        save_path=str(save_path)
    )
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "Dataset" in df.columns
    assert "Best Classical (P2)" in df.columns
    assert save_path.exists()
    assert (tmp_path / "comparison.csv").exists()


def test_generate_radar_chart(tmp_path):
    """Tests performance metrics polar spider chart visualization."""
    save_path = tmp_path / "radar.png"
    
    model_results = {
        "Best Classical": {"auc": 0.82, "f1_macro": 0.78, "mcc": 0.61, "precision": 0.80, "recall": 0.76},
        "Best Deep": {"auc": 0.85, "f1_macro": 0.81, "mcc": 0.66, "precision": 0.83, "recall": 0.79},
        "Ensemble": {"auc": 0.88, "f1_macro": 0.84, "mcc": 0.72, "precision": 0.86, "recall": 0.82},
        "Tuned Ensemble": {"auc": 0.89, "f1_macro": 0.85, "mcc": 0.74, "precision": 0.87, "recall": 0.83}
    }
    
    Phase5Evaluator.generate_radar_chart(
        model_results=model_results,
        dataset_name="pima",
        save_path=str(save_path)
    )
    assert save_path.exists()


def test_generate_phase5_markdown_report(tmp_path):
    """Tests summary report generator."""
    save_path = tmp_path / "phase5_report.md"
    
    all_results = {
        "pima": {
            "Best Classical": {"auc": 0.781, "f1": 0.72, "mcc": 0.45, "brier": 0.142},
            "XGBoost": {"auc": 0.862, "f1": 0.81, "mcc": 0.62, "brier": 0.115},
            "Ensemble": {"auc": 0.886, "f1": 0.84, "mcc": 0.68, "brier": 0.102},
            "Tuned Ensemble": {"auc": 0.891, "f1": 0.85, "mcc": 0.70, "brier": 0.098}
        }
    }
    
    Phase5Evaluator.generate_phase5_markdown_report(
        all_results=all_results,
        output_path=str(save_path)
    )
    assert save_path.exists()
    
    with open(save_path, "r") as f:
        content = f.read()
    assert "PIMA" in content
    assert "Stacking Ensemble" in content

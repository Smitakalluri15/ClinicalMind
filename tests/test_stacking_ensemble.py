import os
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from src.models.stacking_ensemble import ClinicalStackingEnsemble
from src.models.gcn_model import PatientInferenceWrapper
from src.models.classical import ClinicalXGBoost
from src.training.train_ensemble import train_stacking_ensemble


def test_stacking_ensemble_binary_logistic(tmp_path):
    # Mock Level-0 OOF predictions (20 samples, 2 models)
    np.random.seed(42)
    oof_train = pd.DataFrame({
        "ModelA": np.random.uniform(0.1, 0.9, size=20),
        "ModelB": np.random.uniform(0.1, 0.9, size=20)
    })
    y_train = np.random.choice([0, 1], size=20)
    y_train[0], y_train[1] = 0, 1 # Ensure both classes are present
    
    ensemble = ClinicalStackingEnsemble(
        dataset_name="mock_dataset",
        meta_learner="logistic",
        level0_model_names=["ModelA", "ModelB"]
    )
    
    standalone_auc = {"ModelA": 0.65, "ModelB": 0.72}
    ensemble.fit(oof_train, y_train, standalone_auc_dict=standalone_auc)
    
    assert ensemble.is_trained
    assert len(ensemble.unpacked_feature_names) == 2
    
    # Test predictions
    test_preds = pd.DataFrame({
        "ModelA": np.random.uniform(0.1, 0.9, size=5),
        "ModelB": np.random.uniform(0.1, 0.9, size=5)
    })
    
    preds = ensemble.predict(test_preds)
    probs = ensemble.predict_proba(test_preds)
    
    assert preds.shape == (5,)
    assert probs.shape == (5, 2)
    
    # Test weight report
    report = ensemble.get_level0_weights_report()
    assert isinstance(report, pd.DataFrame)
    assert list(report.columns) == ["level0_model", "weight_in_ensemble", "standalone_oof_auc", "contribution_rank"]
    assert len(report) == 2
    assert report["level0_model"].iloc[0] in ["ModelA", "ModelB"]


def test_stacking_ensemble_multiclass_lightgbm():
    # Mock Level-0 OOF predictions (30 samples, 2 models, 3 classes)
    np.random.seed(42)
    # Each cell is a list of 3 probabilities
    model_a_preds = [list(x) for x in np.random.dirichlet(np.ones(3), size=30)]
    model_b_preds = [list(x) for x in np.random.dirichlet(np.ones(3), size=30)]
    
    oof_train = pd.DataFrame({
        "ModelA": model_a_preds,
        "ModelB": model_b_preds
    })
    y_train = np.random.choice([0, 1, 2], size=30)
    y_train[0], y_train[1], y_train[2] = 0, 1, 2
    
    ensemble = ClinicalStackingEnsemble(
        dataset_name="mock_multiclass",
        meta_learner="lightgbm",
        level0_model_names=["ModelA", "ModelB"]
    )
    ensemble.fit(oof_train, y_train)
    
    assert ensemble.is_trained
    # 2 models * 3 classes = 6 unpacked features
    assert len(ensemble.unpacked_feature_names) == 6
    
    test_preds = pd.DataFrame({
        "ModelA": [list(x) for x in np.random.dirichlet(np.ones(3), size=5)],
        "ModelB": [list(x) for x in np.random.dirichlet(np.ones(3), size=5)]
    })
    
    preds = ensemble.predict(test_preds)
    probs = ensemble.predict_proba(test_preds)
    
    assert preds.shape == (5,)
    assert probs.shape == (5, 3)


def test_patient_inference_wrapper_ensemble(tmp_path):
    # Setup mock fitted model and stacking ensemble
    np.random.seed(42)
    oof_train = pd.DataFrame({
        "XGBoost": np.random.uniform(0.1, 0.9, size=20)
    })
    y_train = np.random.choice([0, 1], size=20)
    y_train[0], y_train[1] = 0, 1
    
    ensemble = ClinicalStackingEnsemble(
        dataset_name="test_inf",
        meta_learner="logistic",
        level0_model_names=["XGBoost"]
    )
    ensemble.fit(oof_train, y_train)
    
    # Mock fitted XGBoost model wrapper
    xgb_wrapper = ClinicalXGBoost(dataset_name="test_inf", n_estimators=5, n_jobs=1)
    X_train_xgb = pd.DataFrame(np.random.randn(20, 4), columns=[f"f_{i}" for i in range(4)])
    xgb_wrapper.fit(X_train_xgb, pd.Series(y_train))
    
    level0_fitted = {"XGBoost": xgb_wrapper}
    
    # Test tabular features inference
    patient_features_tab = np.random.randn(1, 4)
    final_prob, details = PatientInferenceWrapper.predict_with_ensemble(
        patient_features=patient_features_tab,
        level0_fitted_models=level0_fitted,
        ensemble_model=ensemble
    )
    assert isinstance(final_prob, float)
    assert "XGBoost" in details
    
    # Test sequence features inference (e.g. MIMIC 3D feature shape)
    # We construct mock patient sequence data (1 patient, 48 hours, 6 vital features)
    # The XGBoost wrapper is fitted on 4 features, but sequence data has 6. Let's make sure shapes align.
    # To simulate sequence input to XGBoost, XGBoost's features must be size 288 (48 * 6).
    # Let's set up a custom XGBoost wrapper with 288 features.
    xgb_seq_wrapper = ClinicalXGBoost(dataset_name="test_seq_inf", n_estimators=5, n_jobs=1)
    X_train_seq_xgb = pd.DataFrame(np.random.randn(20, 288))
    xgb_seq_wrapper.fit(X_train_seq_xgb, pd.Series(y_train))
    
    level0_seq_fitted = {"XGBoost": xgb_seq_wrapper}
    
    patient_features_seq = np.random.randn(1, 48, 6)
    final_prob_seq, details_seq = PatientInferenceWrapper.predict_with_ensemble(
        patient_features=patient_features_seq,
        level0_fitted_models=level0_seq_fitted,
        ensemble_model=ensemble
    )
    assert isinstance(final_prob_seq, float)
    assert "XGBoost" in details_seq

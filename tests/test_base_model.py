import os
from typing import Optional
import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
import joblib

from src.models.base import ClinicalBaseModel, MetricsDict
from src.models.classical import (
    ClinicalLogisticRegression,
    ClinicalDecisionTree,
    ClinicalRandomForest,
    ClinicalGradientBoosting,
    ClinicalSVM,
    ClinicalKNN,
    ClinicalNaiveBayes,
    ClinicalXGBoost,
    ClinicalLightGBM,
)
from src.models.registry import get_model, list_models, get_tree_models


class DummySklearnWrapper(ClinicalBaseModel):
    """Dummy wrapper to test the concrete base class implementation."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        self.model = LogisticRegression(**kwargs)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "DummySklearnWrapper":
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or not hasattr(self.model, "coef_"):
            return None
        return pd.Series(np.abs(self.model.coef_[0]), index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "DummySklearnWrapper":
        return joblib.load(path)


@pytest.fixture
def binary_data():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    feature_names = [f"feat_{i}" for i in range(5)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")
    return X_df, y_series


@pytest.fixture
def multiclass_data():
    X, y = make_classification(n_samples=50, n_features=5, n_classes=3, n_informative=3, random_state=42)
    feature_names = [f"feat_{i}" for i in range(5)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")
    return X_df, y_series


def test_abc_instantiation_fails():
    with pytest.raises(TypeError):
        ClinicalBaseModel()  # type: ignore


def test_base_wrapper_flow(tmp_path, binary_data):
    X, y = binary_data
    wrapper = DummySklearnWrapper(dataset_name="pima")
    
    assert "trained=False" in repr(wrapper)
    assert "dataset=pima" in repr(wrapper)

    wrapper.fit(X, y)
    assert wrapper.is_trained
    assert "trained=True" in repr(wrapper)
    assert wrapper.feature_names == list(X.columns)
    
    preds = wrapper.predict(X)
    assert preds.shape == (50,)
    
    probs = wrapper.predict_proba(X)
    assert probs.shape == (50, 2)

    fi = wrapper.get_feature_importances()
    assert isinstance(fi, pd.Series)
    assert list(fi.index) == list(X.columns)

    metrics = wrapper.evaluate(X, y)
    required_keys = {"auc", "f1_macro", "f1_weighted", "mcc", "precision", "recall", "avg_precision"}
    assert set(metrics.keys()) == required_keys
    for k, val in metrics.items():
        assert isinstance(val, float)
        assert -1.0 <= val <= 1.0

    save_path = tmp_path / "dummy_model.joblib"
    wrapper.save(str(save_path))
    assert save_path.exists()

    loaded = DummySklearnWrapper.load(str(save_path))
    assert loaded.is_trained
    assert loaded.dataset_name == "pima"
    assert loaded.feature_names == list(X.columns)
    
    preds_loaded = loaded.predict(X)
    assert np.array_equal(preds, preds_loaded)


def test_concrete_models_binary(binary_data):
    X, y = binary_data
    models_to_test = list_models()
    
    for model_name in models_to_test:
        model = get_model(model_name, dataset_name="uci_heart")
        
        # Test fit
        model.fit(X, y)
        assert model.is_trained
        
        # Test predict
        preds = model.predict(X)
        assert preds.shape == (50,)
        
        probs = model.predict_proba(X)
        assert probs.shape == (50, 2)
        
        # Test evaluate
        metrics = model.evaluate(X, y)
        required_keys = {"auc", "f1_macro", "f1_weighted", "mcc", "precision", "recall", "avg_precision"}
        assert set(metrics.keys()) == required_keys
        
        # Test feature importances
        fi = model.get_feature_importances()
        if model_name in get_tree_models() or model_name == "logistic_regression":
            assert isinstance(fi, pd.Series)
            assert len(fi) == X.shape[1]
        else:
            assert fi is None


def test_concrete_models_multiclass(multiclass_data):
    X, y = multiclass_data
    models_to_test = list_models()
    
    for model_name in models_to_test:
        model = get_model(model_name, dataset_name="kaggle_symptom")
        
        # Test fit
        model.fit(X, y)
        assert model.is_trained
        
        # Test predict
        preds = model.predict(X)
        assert preds.shape == (50,)
        
        probs = model.predict_proba(X)
        assert probs.shape == (50, 3)
        
        # Test evaluate
        metrics = model.evaluate(X, y)
        required_keys = {"auc", "f1_macro", "f1_weighted", "mcc", "precision", "recall", "avg_precision"}
        assert set(metrics.keys()) == required_keys

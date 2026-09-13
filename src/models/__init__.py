import sys
from typing import Any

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
from src.models.stacking_ensemble import ClinicalStackingEnsemble
from src.models.registry import (
    MODEL_REGISTRY,
    get_model,
    list_models,
    get_tree_models,
    ModelRegistry,
)

# Lazy imports mapping
_LAZY_IMPORTS = {
    "ClinicalMLP": "src.models.mlp",
    "ClinicalTabNet": "src.models.tabnet_model",
    "ClinicalNODE": "src.models.node_model",
    "ClinicalLSTM": "src.models.lstm_model",
    "ClinicalTransformer": "src.models.transformer_model",
    "ClinicalGCN": "src.models.gcn_model",
    "PatientInferenceWrapper": "src.models.gcn_model",
}

def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        module_path = _LAZY_IMPORTS[name]
        import importlib
        module = importlib.import_module(module_path)
        val = getattr(module, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_IMPORTS.keys()))

__all__ = [
    "ClinicalBaseModel",
    "MetricsDict",
    "ClinicalLogisticRegression",
    "ClinicalDecisionTree",
    "ClinicalRandomForest",
    "ClinicalGradientBoosting",
    "ClinicalSVM",
    "ClinicalKNN",
    "ClinicalNaiveBayes",
    "ClinicalXGBoost",
    "ClinicalLightGBM",
    "ClinicalMLP",
    "ClinicalTabNet",
    "ClinicalNODE",
    "ClinicalLSTM",
    "ClinicalTransformer",
    "ClinicalGCN",
    "PatientInferenceWrapper",
    "ClinicalStackingEnsemble",
    "MODEL_REGISTRY",
    "get_model",
    "list_models",
    "get_tree_models",
    "ModelRegistry",
]

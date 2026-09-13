import sys
from typing import Any

# Map symbols to their module paths for lazy loading
_LAZY_IMPORTS = {
    "ClassicalTrainer": "src.training.trainer",
    "ClinicalTrainer": "src.training.trainer",
    "plot_training_curves": "src.training.trainer",
    "ClinicalDataset": "src.training.data_loaders",
    "SequenceDataset": "src.training.data_loaders",
    "get_data_loaders": "src.training.data_loaders",
    "ClinicalEvaluator": "src.training.evaluator",
    "delong_roc_test": "src.training.evaluator",
    "MLflowModelRegistry": "src.training.model_registry",
    "OOFGenerator": "src.training.oof_generator",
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

__all__ = list(_LAZY_IMPORTS.keys())

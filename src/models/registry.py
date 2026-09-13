from typing import Dict, Type, List
from src.models.base import ClinicalBaseModel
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

# Registry mapping unique keys to wrapper class types
MODEL_REGISTRY: Dict[str, Type[ClinicalBaseModel]] = {
    "logistic_regression": ClinicalLogisticRegression,
    "decision_tree": ClinicalDecisionTree,
    "random_forest": ClinicalRandomForest,
    "gradient_boosting": ClinicalGradientBoosting,
    "svm": ClinicalSVM,
    "knn": ClinicalKNN,
    "naive_bayes": ClinicalNaiveBayes,
    "xgboost": ClinicalXGBoost,
    "lightgbm": ClinicalLightGBM,
}


def get_model(name: str, dataset_name: str, **kwargs) -> ClinicalBaseModel:
    """Instantiates a model wrapper by name.

    Args:
        name: Registry key of the model.
        dataset_name: Name of the dataset context.
        kwargs: Hyperparameters to pass to the wrapper.

    Returns:
        ClinicalBaseModel: An instance of a model wrapper.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model '{name}' is not registered. "
            f"Available models: {list_models()}"
        )
    model_class = MODEL_REGISTRY[name]
    return model_class(dataset_name=dataset_name, **kwargs)


def list_models() -> List[str]:
    """Returns a list of all registered model registry keys."""
    return list(MODEL_REGISTRY.keys())


def get_tree_models() -> List[str]:
    """Returns registry keys of models supporting tree-based feature importances."""
    return [
        "decision_tree",
        "random_forest",
        "gradient_boosting",
        "xgboost",
        "lightgbm",
    ]


class ModelRegistry:
    """Helper class registry namespace matching Phase 2 specifications."""
    MODEL_REGISTRY = MODEL_REGISTRY

    @staticmethod
    def get_model(name: str, dataset_name: str, **kwargs) -> ClinicalBaseModel:
        return get_model(name, dataset_name, **kwargs)

    @staticmethod
    def list_models() -> List[str]:
        return list_models()

    @staticmethod
    def get_tree_models() -> List[str]:
        return get_tree_models()

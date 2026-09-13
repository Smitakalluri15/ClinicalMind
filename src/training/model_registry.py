import os
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import mlflow.sklearn
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

from src.utils.logger import get_logger

logger = get_logger()


class MLflowModelRegistry:
    """Handles logging, registry, and deployment lifecycle stage transitions for ClinicalMind models."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def register_model(
        model_name: str,
        model_obj: Any,
        metrics: Dict[str, float],
        dataset_name: str,
        tags_dict: Optional[Dict[str, Any]] = None
    ) -> Any:
        """Logs the model wrapper, sets registry tags, and transitions to Staging/Production based on AUC targets.

        Args:
            model_name: Name of the model architecture (e.g. 'TabNet', 'LSTM', 'GCN').
            model_obj: Trained model object (PyTorch nn.Module or Scikit-Learn wrapper).
            metrics: Metrics dict containing val_auc and test_auc values.
            dataset_name: Evaluated dataset name.
            tags_dict: Optional metadata tags to include.

        Returns:
            ModelVersion: Registered MLflow model version information.
        """
        logger.info(f"Registering model {model_name} for dataset {dataset_name} in MLflow Model Registry...")
        
        # Start a local MLflow run if no active run exists
        active_run = mlflow.active_run()
        should_end_run = False
        if active_run is None:
            try:
                mlflow.set_experiment(f"ClinicalMind_{dataset_name}")
            except Exception as e_exp:
                logger.debug(f"Failed to set experiment ClinicalMind_{dataset_name}: {e_exp}")
            run = mlflow.start_run(run_name=f"Register_{dataset_name}_{model_name}")
            should_end_run = True
        else:
            run = active_run
            
        try:
            # 1. Log the model using the correct serialization library
            if isinstance(model_obj, nn.Module):
                mlflow.pytorch.log_model(model_obj, artifact_path="model")
            else:
                mlflow.sklearn.log_model(model_obj, artifact_path="model")
                
            # Log metrics and set system tags
            mlflow.log_metrics(metrics)
            
            phase = tags_dict.get("phase", "3") if tags_dict else "3"
            is_best = tags_dict.get("is_best", False) if tags_dict else False
            
            mlflow.set_tags({
                "dataset": dataset_name,
                "model_type": model_name,
                "phase": str(phase),
                "is_best": str(is_best)
            })
            
            # 2. Register model in MLflow registry
            registered_model_name = f"ClinicalMind_{dataset_name}_{model_name}"
            model_uri = f"runs:/{run.info.run_id}/model"
            
            logger.info(f"Registering model URI {model_uri} under name: {registered_model_name}")
            model_version = mlflow.register_model(model_uri, registered_model_name)
            
            # 3. Transition stage logic based on metrics
            client = MlflowClient()
            val_auc = metrics.get("val_auc", metrics.get("val_accuracy", 0.0))
            test_auc = metrics.get("test_auc", metrics.get("test_accuracy", 0.0))
            
            # Query all runs in this experiment to see if this run has the best validation performance
            is_best_val = True
            try:
                runs = client.search_runs(
                    experiment_ids=[run.info.experiment_id],
                    filter_string=f"tags.dataset = '{dataset_name}' and tags.model_type = '{model_name}'",
                    order_by=["metrics.val_auc DESC"]
                )
                if len(runs) > 1:
                    # Look at the best prior run (index 1 if index 0 is our current run)
                    prior_best_auc = 0.0
                    for r in runs:
                        if r.info.run_id != run.info.run_id:
                            prior_best_auc = r.data.metrics.get("val_auc", r.data.metrics.get("val_accuracy", 0.0))
                            break
                    if val_auc <= prior_best_auc:
                        is_best_val = False
            except Exception as e_search:
                logger.debug(f"Failed to query best MLflow runs, skipping staging checks: {e_search}")
                
            # Staging Transition: if validation performance exceeds the best prior model
            if is_best_val:
                client.transition_model_version_stage(
                    name=registered_model_name,
                    version=model_version.version,
                    stage="Staging"
                )
                logger.info(f"Model version {model_version.version} of {registered_model_name} transitioned to Staging.")
                
            # Production Transition: only if test performance exceeds ClinicalMind target threshold (> 0.85)
            if test_auc > 0.85:
                client.transition_model_version_stage(
                    name=registered_model_name,
                    version=model_version.version,
                    stage="Production"
                )
                logger.info(f"Model version {model_version.version} of {registered_model_name} transitioned to Production.")
                
            return model_version
            
        finally:
            if should_end_run:
                mlflow.end_run()

    @staticmethod
    def get_best_models(dataset_name: str) -> Dict[str, str]:
        """Queries MLflow model registry and returns URIs of the best staging/production models for a dataset.

        Args:
            dataset_name: Name of the evaluated dataset.

        Returns:
            Dict[str, str]: Mapping of model names (e.g. 'XGBoost', 'TabNet') to their model URIs.
        """
        logger.info(f"Querying best registered models for dataset: {dataset_name}")
        client = MlflowClient()
        best_models = {}
        
        prefix = f"ClinicalMind_{dataset_name}_"
        default_types = ["LogisticRegression", "XGBoost", "TabNet", "LSTM", "GCN", "Transformer", "MLP", "NODE"]
        
        try:
            registered_models = client.search_registered_models()
            model_types = set(default_types)
            for rm in registered_models:
                if rm.name.startswith(prefix):
                    m_type = rm.name[len(prefix):]
                    model_types.add(m_type)
        except Exception as e:
            logger.warning(f"Failed to query registered models via search_registered_models: {e}. Falling back to default list.")
            model_types = set(default_types)
            
        for m_type in model_types:
            reg_name = f"ClinicalMind_{dataset_name}_{m_type}"
            try:
                # Get latest versions transitioned to Production, Staging, or None
                versions = client.get_latest_versions(reg_name, stages=["Production", "Staging"])
                if not versions:
                    versions = client.get_latest_versions(reg_name, stages=["None"])
                    
                if versions:
                    best_version = versions[0]
                    best_models[m_type] = f"models:/{reg_name}/{best_version.version}"
                    logger.info(f"Found best version {best_version.version} of {reg_name} (Stage: {best_version.current_stage})")
            except Exception:
                # Model name not registered yet, skip it
                pass
                
        return best_models

    @staticmethod
    def load_model(model_uri: str) -> Any:
        """Loads and returns a registered model from MLflow using a fallback loading chain.

        Args:
            model_uri: MLflow model URI path (e.g. 'models:/ClinicalMind_uci_heart_disease_XGBoost/1').

        Returns:
            object: The loaded model module/object.
        """
        logger.info(f"Attempting to load model from URI: {model_uri}")
        try:
            # Attempt PyTorch model load
            return mlflow.pytorch.load_model(model_uri)
        except Exception as e_pt:
            logger.debug(f"PyTorch load failed for {model_uri}, trying sklearn: {e_pt}")
            try:
                # Attempt Scikit-Learn model load
                return mlflow.sklearn.load_model(model_uri)
            except Exception as e_sk:
                logger.debug(f"Sklearn load failed for {model_uri}, trying pyfunc fallback: {e_sk}")
                try:
                    # Fallback to general pyfunc load
                    return mlflow.pyfunc.load_model(model_uri)
                except Exception as e_py:
                    logger.error(f"All MLflow load strategies failed for URI {model_uri}: {e_py}")
                    raise RuntimeError(f"Failed to load MLflow model from {model_uri}") from e_py

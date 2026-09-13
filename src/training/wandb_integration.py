import os
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from src.utils.logger import get_logger

logger = get_logger()

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class WandBSweepLogger:
    """Handles W&B Sweep configuration, execution, and replaying of Optuna studies."""

    def __init__(self, project_name: str = "clinicalmind", entity: Optional[str] = None) -> None:
        """Initializes the WandBSweepLogger.

        Args:
            project_name: Name of W&B project.
            entity: Optional W&B username or team entity.
        """
        self.project_name = project_name
        self.entity = entity
        self.enabled = WANDB_AVAILABLE
        self.offline_mode = False

        if not self.enabled:
            logger.info("Weights & Biases package is not installed. W&B logging skipped.")
            return

        api_key = os.environ.get("WANDB_API_KEY")
        if not api_key:
            print("W&B API Key is missing. WANDB_API_KEY environment variable is not set.")
            print("W&B logging skipped (no API key) — Optuna results still saved to SQLite")
            os.environ["WANDB_MODE"] = "offline"
            self.offline_mode = True
        else:
            self.offline_mode = False

        try:
            wandb.login()
        except Exception as e:
            logger.warning(f"wandb.login failed: {e}. Running in offline mode.")
            os.environ["WANDB_MODE"] = "offline"
            self.offline_mode = True

    def create_sweep_config(self, model_name: str, dataset_name: str) -> Dict[str, Any]:
        """Creates W&B sweep configuration dictionary matching Optuna search spaces."""
        model_key = model_name.lower().replace("_", "").replace("-", "")
        metric_name = "val_f1" if "kaggle" in dataset_name.lower() else "val_auc"

        parameters = {}
        if model_key == "xgboost":
            parameters = {
                "n_estimators": {"values": list(range(100, 650, 50))},
                "learning_rate": {"distribution": "log_uniform_values", "min": 0.005, "max": 0.3},
                "max_depth": {"distribution": "int_uniform", "min": 3, "max": 10},
                "subsample": {"distribution": "uniform", "min": 0.5, "max": 1.0},
                "colsample_bytree": {"distribution": "uniform", "min": 0.5, "max": 1.0},
                "reg_alpha": {"distribution": "log_uniform_values", "min": 1e-8, "max": 10.0},
                "reg_lambda": {"distribution": "log_uniform_values", "min": 1e-8, "max": 10.0},
                "min_child_weight": {"distribution": "int_uniform", "min": 1, "max": 10}
            }
        elif model_key == "lightgbm":
            parameters = {
                "n_estimators": {"values": list(range(100, 650, 50))},
                "learning_rate": {"distribution": "log_uniform_values", "min": 0.005, "max": 0.3},
                "num_leaves": {"distribution": "int_uniform", "min": 15, "max": 127},
                "min_child_samples": {"distribution": "int_uniform", "min": 5, "max": 100},
                "colsample_bytree": {"distribution": "uniform", "min": 0.5, "max": 1.0},
                "reg_alpha": {"distribution": "log_uniform_values", "min": 1e-8, "max": 10.0},
                "reg_lambda": {"distribution": "log_uniform_values", "min": 1e-8, "max": 10.0}
            }
        elif model_key == "randomforest":
            parameters = {
                "n_estimators": {"values": list(range(100, 550, 50))},
                "max_depth": {"distribution": "int_uniform", "min": 3, "max": 20},
                "max_features": {"values": ["sqrt", "log2", "None"]},
                "min_samples_leaf": {"distribution": "int_uniform", "min": 1, "max": 10},
                "min_samples_split": {"distribution": "int_uniform", "min": 2, "max": 20}
            }
        elif model_key == "tabnet":
            parameters = {
                "n_d": {"distribution": "int_uniform", "min": 8, "max": 128},
                "n_steps": {"distribution": "int_uniform", "min": 3, "max": 10},
                "gamma": {"distribution": "uniform", "min": 1.0, "max": 2.0},
                "lambda_sparse": {"distribution": "log_uniform_values", "min": 1e-6, "max": 1e-2}
            }
        elif model_key == "mlp":
            parameters = {
                "preset_idx": {"values": [0, 1, 2]},
                "learning_rate": {"distribution": "log_uniform_values", "min": 1e-5, "max": 1e-2},
                "weight_decay": {"distribution": "log_uniform_values", "min": 1e-6, "max": 1e-1}
            }
        elif model_key == "lstm":
            parameters = {
                "hidden_size": {"values": list(range(32, 288, 32))},
                "num_layers": {"distribution": "int_uniform", "min": 1, "max": 3},
                "dropout": {"distribution": "uniform", "min": 0.1, "max": 0.5},
                "learning_rate": {"distribution": "log_uniform_values", "min": 1e-4, "max": 5e-3}
            }
        else:
            raise ValueError(f"Unsupported model for W&B sweep config: {model_name}")

        return {
            "method": "bayes",
            "metric": {"name": metric_name, "goal": "maximize"},
            "parameters": parameters,
            "early_terminate": {"type": "hyperband", "min_iter": 5}
        }

    def run_sweep(
        self,
        model_name: str,
        dataset_name: str,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        n_runs: int = 20
    ) -> Optional[str]:
        """Runs a W&B sweep to optimize hyperparameters over the training splits."""
        if not self.enabled:
            print("W&B logging skipped (no API key) — Optuna results still saved to SQLite")
            return None

        sweep_config = self.create_sweep_config(model_name, dataset_name)
        try:
            sweep_id = wandb.sweep(sweep_config, project=self.project_name, entity=self.entity)
        except Exception as e:
            logger.warning(f"Failed to initialize W&B sweep: {e}")
            return None

        def train_fn():
            with wandb.init() as run:
                params = dict(wandb.config)
                model_key = model_name.lower().replace("_", "").replace("-", "")

                try:
                    # Classical ML wrappers
                    if model_key in ["xgboost", "lightgbm", "randomforest", "logisticregression", "decisiontree", "svm", "knn", "naivebayes"]:
                        if "max_features" in params and params["max_features"] == "None":
                            params["max_features"] = None
                        
                        registry_map = {
                            "xgboost": "xgboost",
                            "lightgbm": "lightgbm",
                            "randomforest": "random_forest",
                            "logisticregression": "logistic_regression",
                            "decisiontree": "decision_tree",
                            "svm": "svm",
                            "knn": "knn",
                            "naivebayes": "naive_bayes"
                        }
                        reg_key = registry_map.get(model_key, model_key)
                        
                        if model_key in ["xgboost", "randomforest"]:
                            params["n_jobs"] = 1
                        
                        from src.models.registry import get_model
                        model = get_model(reg_key, dataset_name, **params)
                        X_tr = X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train
                        X_va = X_val.reshape(X_val.shape[0], -1) if X_val.ndim == 3 else X_val
                        
                        model.fit(X_tr, pd.Series(y_train))
                        metrics = model.evaluate(X_va, pd.Series(y_val))

                    # Deep models
                    elif model_key == "tabnet":
                        from src.models.tabnet_model import ClinicalTabNet
                        model = ClinicalTabNet(n_features=X_train.shape[1], n_classes=len(np.unique(y_train)), **params)
                        X_tr_df = pd.DataFrame(X_train)
                        X_va_df = pd.DataFrame(X_val)
                        model.fit(X_tr_df, pd.Series(y_train), X_val=X_va_df, y_val=pd.Series(y_val))
                        metrics = model.evaluate(X_va_df, pd.Series(y_val))

                    elif model_key == "mlp":
                        arch_presets = [
                            {"hidden_dims": [256, 128]},
                            {"hidden_dims": [512, 256, 128]},
                            {"hidden_dims": [128, 64]}
                        ]
                        preset_idx = params.get("preset_idx", 0)
                        hidden_dims = arch_presets[preset_idx]["hidden_dims"]
                        dropout_rates = [0.1] * len(hidden_dims)

                        from src.models.mlp import ClinicalMLP
                        model = ClinicalMLP(n_features=X_train.shape[1], n_classes=len(np.unique(y_train)), hidden_dims=hidden_dims, dropout_rates=dropout_rates)
                        
                        from src.training.data_loaders import ClinicalDataset
                        from src.training.trainer import ClinicalTrainer
                        import torch.nn as nn
                        import torch

                        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
                        model.to(device)
                        train_loader = DataLoader(ClinicalDataset(X_train, y_train), batch_size=128, shuffle=True)
                        val_loader = DataLoader(ClinicalDataset(X_val, y_val), batch_size=128, shuffle=False)
                        optimizer = torch.optim.AdamW(model.parameters(), lr=params.get("learning_rate", 1e-3), weight_decay=params.get("weight_decay", 1e-4))
                        criterion = nn.CrossEntropyLoss() if len(np.unique(y_train)) > 2 else nn.BCEWithLogitsLoss()

                        trainer = ClinicalTrainer(model=model, optimizer=optimizer, criterion=criterion, device=device)
                        trainer.fit(train_loader, val_loader, epochs=2)
                        metrics = trainer.evaluate(val_loader)

                    elif model_key == "lstm":
                        from src.models.lstm_model import ClinicalLSTM
                        from src.training.data_loaders import SequenceDataset
                        from src.training.trainer import ClinicalTrainer
                        import torch.nn as nn
                        import torch

                        model = ClinicalLSTM(input_size=X_train.shape[2], hidden_size=params.get("hidden_size", 64), num_layers=params.get("num_layers", 1), dropout=params.get("dropout", 0.1), n_classes=1)
                        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
                        model.to(device)
                        train_loader = DataLoader(SequenceDataset(X_train, y_train), batch_size=64, shuffle=True)
                        val_loader = DataLoader(SequenceDataset(X_val, y_val), batch_size=64, shuffle=False)
                        optimizer = torch.optim.AdamW(model.parameters(), lr=params.get("learning_rate", 1e-3))
                        criterion = nn.BCEWithLogitsLoss()

                        trainer = ClinicalTrainer(model=model, optimizer=optimizer, criterion=criterion, device=device)
                        trainer.fit(train_loader, val_loader, epochs=2)
                        metrics = trainer.evaluate(val_loader)

                    else:
                        raise ValueError(f"Unknown model key for sweep: {model_name}")

                    # W&B Logging
                    val_auc = metrics.get("auc", 0.0)
                    val_f1 = metrics.get("f1_macro", 0.0) if "f1_macro" in metrics else metrics.get("f1", 0.0)
                    val_mcc = metrics.get("mcc", 0.0)
                    
                    wandb.log({
                        "val_auc": val_auc,
                        "val_f1": val_f1,
                        "val_mcc": val_mcc,
                        "val_precision": metrics.get("precision", 0.0),
                        "val_recall": metrics.get("recall", 0.0),
                        "val_avg_precision": metrics.get("avg_precision", 0.0)
                    })

                except Exception as e:
                    logger.warning(f"Sweep run iteration execution failed: {e}")
                    wandb.log({"val_auc": 0.0, "val_f1": 0.0, "val_mcc": 0.0})

        try:
            wandb.agent(sweep_id, function=train_fn, count=n_runs)
        except Exception as e:
            logger.warning(f"Failed to execute W&B Sweep Agent: {e}")

        return sweep_id

    def log_optuna_study_to_wandb(self, study: Any, dataset_name: str, model_name: str) -> None:
        """Replays all completed trial records from an Optuna study into W&B runs for visualization."""
        if not self.enabled:
            print("W&B logging skipped (no API key) — Optuna results still saved to SQLite")
            return

        print(f"Replaying Optuna study trials to W&B for {dataset_name}_{model_name}...")
        for trial in study.trials:
            val = trial.value if trial.value is not None else 0.0
            
            try:
                run = wandb.init(
                    project=self.project_name,
                    entity=self.entity,
                    name=f"{dataset_name}_{model_name}_trial{trial.number}",
                    config=trial.params,
                    reinit=True
                )
                with run:
                    wandb.log({
                        "val_auc": val,
                        "trial_number": trial.number,
                        "state": str(trial.state)
                    })
            except Exception as e:
                logger.warning(f"Failed to log Optuna trial {trial.number} to W&B: {e}")

    def generate_summary_dashboard(self, dataset_names: List[str], model_names: List[str]) -> None:
        """Collects the optimal results from Optuna storage database and logs a comparison table to W&B."""
        if not self.enabled:
            return

        import optuna
        rows = []
        for dataset in dataset_names:
            for model in model_names:
                study_name = f"{dataset}_{model}"
                try:
                    study = optuna.load_study(study_name=study_name, storage="sqlite:///data/processed/optuna/clinicalmind.db")
                    rows.append({
                        "Dataset": dataset,
                        "Model": model,
                        "Best_Value": study.best_value,
                        "Best_Params": str(study.best_params)
                    })
                except Exception:
                    pass

        if not rows:
            summary_path = "data/processed/results/phase5_ensemble_summary.csv"
            if os.path.exists(summary_path):
                try:
                    summary_df = pd.read_csv(summary_path)
                    print("Found ensemble summary CSV. Logging summary dashboard to W&B...")
                    run = wandb.init(
                        project=self.project_name,
                        entity=self.entity,
                        name="ensemble_summary_dashboard",
                        job_type="summary",
                        reinit=True
                    )
                    with run:
                        wandb.log({"summary_table": wandb.Table(dataframe=summary_df)})
                    return
                except Exception as e:
                    logger.warning(f"Failed to load summary CSV: {e}")
            logger.info("No Optuna study results found in sqlite storage to generate dashboard.")
            return

        summary_df = pd.DataFrame(rows)
        print("Logging summary dashboard to W&B...")
        try:
            run = wandb.init(
                project=self.project_name,
                entity=self.entity,
                name="optuna_summary_dashboard",
                job_type="summary",
                reinit=True
            )
            with run:
                wandb.log({"summary_table": wandb.Table(dataframe=summary_df)})
        except Exception as e:
            logger.warning(f"Failed to log summary dashboard: {e}")

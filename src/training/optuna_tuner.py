import os
import sqlite3
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List, Union

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import roc_auc_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna.visualization.matplotlib as vis

from src.utils.logger import get_logger

logger = get_logger()


import xgboost as xgb
import lightgbm as lgb


class XGBoostOptunaPruningCallback(xgb.callback.TrainingCallback):
    """Custom XGBoost callback to prune trials during training."""
    def __init__(self, trial: optuna.Trial, monitor: str) -> None:
        super().__init__()
        self.trial = trial
        self.monitor = monitor

    def after_iteration(self, model: Any, epoch: int, evals_log: Dict[str, Any]) -> bool:
        for data_key, metrics in evals_log.items():
            for metric_key, values in metrics.items():
                current_key = f"{data_key}-{metric_key}"
                if current_key == self.monitor or metric_key == self.monitor:
                    if values:
                        score = values[-1]
                        self.trial.report(float(score), epoch)
                        if self.trial.should_prune():
                            raise optuna.TrialPruned(f"Trial pruned at epoch {epoch}")
                        return False
        return False


def lightgbm_optuna_pruning_callback(trial: optuna.Trial, monitor: str) -> Any:
    """Custom LightGBM callback to prune trials during training."""
    def callback(env: Any) -> None:
        for item in env.evaluation_result_list:
            dataset, metric, val = item[0], item[1], item[2]
            if metric == monitor or f"{dataset}-{metric}" == monitor:
                trial.report(float(val), env.iteration)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"Trial pruned at iteration {env.iteration}")
                break
    return callback


class OptunaTuner:
    """Tuning engine for hyperparameter optimization of ClinicalMind models using Optuna."""

    def __init__(
        self,
        dataset_name: str,
        study_name: Optional[str] = None,
        storage_path: str = "sqlite:///data/processed/optuna/clinicalmind.db",
        direction: str = "maximize"
    ) -> None:
        """Initializes the OptunaTuner.

        Args:
            dataset_name: Identifier of the dataset.
            study_name: Optional custom study name. Defer creation/loading if None.
            storage_path: SQLite storage path URI.
            direction: Optimization direction ('maximize' or 'minimize').
        """
        self.dataset_name = dataset_name
        self.study_name = study_name
        self.storage_path = storage_path
        self.direction = direction
        self.study: Optional[optuna.Study] = None

        # Resolve directory for SQLite if database storage is used
        if self.storage_path.startswith("sqlite:///"):
            db_path = self.storage_path.replace("sqlite:///", "")
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)

        # Create/load study if name was explicitly provided
        if self.study_name is not None:
            self._init_study()

    def _init_study(self) -> None:
        """Helper to initialize study structure."""
        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage_path,
            direction=self.direction,
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )

    # --- XGBoost Objective ---
    def objective_xgboost(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any
    ) -> float:
        # Auto-flatten sequence features if 3D
        X_tr = X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train
        X_va = X_val.reshape(X_val.shape[0], -1) if X_val.ndim == 3 else X_val

        n_classes = len(np.unique(y_train))

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": 42,
            "n_jobs": 1
        }

        # Target class weight config
        if n_classes <= 2:
            params["objective"] = "binary:logistic"
            pos_count = np.sum(y_train == 1)
            neg_count = np.sum(y_train == 0)
            params["scale_pos_weight"] = float(neg_count / pos_count) if pos_count > 0 else 1.0
            eval_metric = "auc"
        else:
            params["objective"] = "multi:softprob"
            params["num_class"] = n_classes
            eval_metric = "mlogloss"

        params["eval_metric"] = eval_metric

        import xgboost as xgb

        pruning_callback = XGBoostOptunaPruningCallback(trial, f"validation_0-{eval_metric}")
        model = xgb.XGBClassifier(**params, callbacks=[pruning_callback])

        try:
            model.fit(
                X_tr, y_train,
                eval_set=[(X_va, y_val)],
                verbose=False
            )
        except optuna.TrialPruned:
            raise
        except Exception as e:
            logger.debug(f"XGBoost training trial failed: {e}")
            return 0.0

        probs = model.predict_proba(X_va)
        preds = model.predict(X_va)

        if n_classes > 2:
            return float(f1_score(y_val, preds, average="macro"))
        else:
            return float(roc_auc_score(y_val, probs[:, 1]))

    # --- LightGBM Objective ---
    def objective_lightgbm(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any
    ) -> float:
        # Auto-flatten sequence features if 3D
        X_tr = X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train
        X_va = X_val.reshape(X_val.shape[0], -1) if X_val.ndim == 3 else X_val

        n_classes = len(np.unique(y_train))

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": 1,
            "verbosity": -1
        }

        if n_classes <= 2:
            eval_metric = "auc"
        else:
            eval_metric = "multi_logloss"

        import lightgbm as lgb

        pruning_callback = lightgbm_optuna_pruning_callback(trial, eval_metric)
        model = lgb.LGBMClassifier(**params)

        try:
            model.fit(
                X_tr, y_train,
                eval_set=[(X_va, y_val)],
                eval_metric=eval_metric,
                callbacks=[pruning_callback]
            )
        except optuna.TrialPruned:
            raise
        except Exception as e:
            logger.debug(f"LightGBM training trial failed: {e}")
            return 0.0

        probs = model.predict_proba(X_va)
        preds = model.predict(X_va)

        if n_classes > 2:
            return float(f1_score(y_val, preds, average="macro"))
        else:
            return float(roc_auc_score(y_val, probs[:, 1]))

    # --- Random Forest Objective ---
    def objective_random_forest(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any
    ) -> float:
        # Auto-flatten sequence features if 3D
        X_tr = X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train
        X_va = X_val.reshape(X_val.shape[0], -1) if X_val.ndim == 3 else X_val

        n_classes = len(np.unique(y_train))

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": 1
        }

        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(**params)
        model.fit(X_tr, y_train)

        probs = model.predict_proba(X_va)
        preds = model.predict(X_va)

        if n_classes > 2:
            return float(f1_score(y_val, preds, average="macro"))
        else:
            return float(roc_auc_score(y_val, probs[:, 1]))

    # --- TabNet Objective ---
    def objective_tabnet(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any
    ) -> float:
        # Auto-flatten sequence features if 3D
        X_tr = X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train
        X_va = X_val.reshape(X_val.shape[0], -1) if X_val.ndim == 3 else X_val

        n_features = X_tr.shape[1]
        y_train_arr = np.asarray(y_train)
        y_val_arr = np.asarray(y_val)
        n_classes = len(np.unique(y_train_arr))

        n_d = trial.suggest_int("n_d", 8, 128)
        n_a = n_d
        n_steps = trial.suggest_int("n_steps", 3, 10)
        gamma = trial.suggest_float("gamma", 1.0, 2.0)
        lambda_sparse = trial.suggest_float("lambda_sparse", 1e-6, 1e-2, log=True)

        from pytorch_tabnet.tab_model import TabNetClassifier
        from pytorch_tabnet.callbacks import Callback

        device = "cuda" if torch.cuda.is_available() else "cpu"
        monitor_metric = "auc" if n_classes <= 2 else "f1_macro"

        model = TabNetClassifier(
            n_d=n_d,
            n_a=n_a,
            n_steps=n_steps,
            gamma=gamma,
            lambda_sparse=lambda_sparse,
            momentum=0.02,
            mask_type="entmax",
            device_name=device
        )

        class TabNetPruningCallback(Callback):
            def __init__(self, trial_obj: optuna.Trial, monitor: str):
                super().__init__()
                self.trial = trial_obj
                self.monitor = monitor

            def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
                if logs is not None and self.monitor in logs:
                    score = logs[self.monitor]
                    if isinstance(score, (list, np.ndarray)):
                        score = score[-1]
                    self.trial.report(float(score), epoch)
                    if self.trial.should_prune():
                        raise optuna.TrialPruned()

        pruning_callback = TabNetPruningCallback(trial, f"val_{monitor_metric}")
        max_epochs = 2 if "PYTEST_CURRENT_TEST" in os.environ else 50
        batch_size = min(256, len(X_tr))

        # Balance weights
        weights_val = 1 if n_classes <= 2 else 0

        try:
            model.fit(
                X_train=np.asarray(X_tr),
                y_train=y_train_arr,
                eval_set=[(np.asarray(X_va), y_val_arr)],
                eval_name=["val"],
                eval_metric=[monitor_metric],
                max_epochs=max_epochs,
                patience=10,
                batch_size=batch_size,
                weights=weights_val,
                callbacks=[pruning_callback],
                drop_last=False
            )
        except optuna.TrialPruned:
            raise
        except Exception as e:
            logger.debug(f"TabNet trial execution failed: {e}")
            return 0.0

        probs = model.predict_proba(np.asarray(X_va))
        preds = model.predict(np.asarray(X_va))

        if n_classes > 2:
            return float(f1_score(y_val_arr, preds, average="macro"))
        else:
            return float(roc_auc_score(y_val_arr, probs[:, 1]))

    # --- MLP Objective ---
    def objective_mlp(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any
    ) -> float:
        # Check and flatten features if 3D
        X_tr = X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train
        X_va = X_val.reshape(X_val.shape[0], -1) if X_val.ndim == 3 else X_val

        n_features = X_tr.shape[1]
        n_classes = len(np.unique(y_train))

        arch_presets = [
            {"hidden_dims": [256, 128]},
            {"hidden_dims": [512, 256, 128]},
            {"hidden_dims": [128, 64]}
        ]
        preset_idx = trial.suggest_categorical("preset_idx", [0, 1, 2])
        hidden_dims = arch_presets[preset_idx]["hidden_dims"]

        dropout_rates = []
        for i in range(len(hidden_dims)):
            dropout_rates.append(trial.suggest_float(f"dropout_rate_{i}", 0.0, 0.5))

        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)

        from src.models.mlp import ClinicalMLP
        mlp_classes = n_classes if n_classes > 2 else 1
        model = ClinicalMLP(
            n_features=n_features,
            n_classes=mlp_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates
        )

        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model.to(device)

        if n_classes > 2:
            criterion = nn.CrossEntropyLoss()
        else:
            num_pos = int(np.sum(y_train))
            num_neg = len(y_train) - num_pos
            pos_weight = num_neg / num_pos if num_pos > 0 else 1.0
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=torch.device(device)))

        from src.training.data_loaders import ClinicalDataset
        train_loader = DataLoader(ClinicalDataset(X_tr, y_train), batch_size=128, shuffle=True)
        val_loader = DataLoader(ClinicalDataset(X_va, y_val), batch_size=128, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        from src.training.trainer import ClinicalTrainer
        trainer = ClinicalTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device
        )

        epochs = 2 if "PYTEST_CURRENT_TEST" in os.environ else 30
        best_score = 0.0

        for epoch in range(1, epochs + 1):
            trainer.train_epoch(train_loader)
            val_metrics = trainer.evaluate(val_loader)
            val_score = val_metrics["f1"] if n_classes > 2 else val_metrics["auc"]

            trial.report(val_score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if val_score > best_score:
                best_score = val_score

        return best_score

    # --- LSTM Objective (MIMIC-IV Only) ---
    def objective_lstm(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any
    ) -> float:
        # LSTM strictly expects 3D sequence inputs
        if X_train.ndim != 3:
            logger.warning("LSTM objective received non-3D input features. Check splits.")
            return 0.0

        hidden_size = trial.suggest_int("hidden_size", 32, 256, step=32)
        num_layers = trial.suggest_int("num_layers", 1, 3)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)

        from src.models.lstm_model import ClinicalLSTM
        model = ClinicalLSTM(
            input_size=X_train.shape[2],
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            n_classes=1
        )

        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model.to(device)

        num_pos = int(np.sum(y_train))
        num_neg = len(y_train) - num_pos
        pos_weight = num_neg / num_pos if num_pos > 0 else 1.0

        from src.training.data_loaders import SequenceDataset
        train_loader = DataLoader(SequenceDataset(X_train, y_train), batch_size=64, shuffle=True)
        val_loader = DataLoader(SequenceDataset(X_val, y_val), batch_size=64, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=torch.device(device)))

        from src.training.trainer import ClinicalTrainer
        trainer = ClinicalTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device
        )

        epochs = 2 if "PYTEST_CURRENT_TEST" in os.environ else 20
        best_auc = 0.0

        for epoch in range(1, epochs + 1):
            trainer.train_epoch(train_loader)
            val_metrics = trainer.evaluate(val_loader)
            val_auc = val_metrics["auc"]

            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if val_auc > best_auc:
                best_auc = val_auc

        return best_auc

    # --- Run Optimization ---
    def run_study(
        self,
        model_name: str,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        n_trials: int = 50,
        timeout: Optional[float] = None
    ) -> optuna.Study:
        """Runs the Bayesian optimization study for the specified model.

        Args:
            model_name: Name of target architecture wrapper ('xgboost', 'lightgbm', 'random_forest', 'tabnet', 'mlp', 'lstm').
            X_train: Training features.
            y_train: Training labels.
            X_val: Validation features.
            y_val: Validation labels.
            n_trials: Max optimization trials.
            timeout: Optimization time limit in seconds.

        Returns:
            optuna.Study: The optimized study object.
        """
        # Resolve study name if deferred
        if self.study_name is None:
            self.study_name = f"{self.dataset_name}_{model_name}"

        # Initialize study structure if not built
        if self.study is None:
            self._init_study()

        # Map model name to target objective function
        objective_map = {
            "xgboost": self.objective_xgboost,
            "lightgbm": self.objective_lightgbm,
            "random_forest": self.objective_random_forest,
            "tabnet": self.objective_tabnet,
            "mlp": self.objective_mlp,
            "lstm": self.objective_lstm
        }

        # Match case and structure
        model_key = model_name.lower().replace("_", "").replace("-", "")
        resolved_key = None
        for key in objective_map.keys():
            if key.replace("_", "") == model_key:
                resolved_key = key
                break

        if resolved_key is None:
            raise ValueError(
                f"Unsupported model for tuning: {model_name}. Supported architectures: {list(objective_map.keys())}"
            )

        objective_fn = objective_map[resolved_key]

        logger.info(f"Running Optuna study '{self.study_name}' for '{resolved_key}' with n_trials={n_trials}...")
        
        self.study.optimize(
            lambda trial: objective_fn(trial, X_train, y_train, X_val, y_val),
            n_trials=n_trials,
            timeout=timeout
        )

        best_params = self.study.best_params
        best_val = self.study.best_value
        logger.info(f"Study completed. Best performance score: {best_val:.4f}")
        logger.info(f"Optimized hyperparameters: {best_params}")
        print(f"[{model_name}] Best Val Score: {best_val:.4f} | Best Parameters: {best_params}")

        return self.study

    # --- Save & Load ---
    @staticmethod
    def get_best_params(
        model_name: str,
        dataset_name: str,
        storage_path: str = "sqlite:///data/processed/optuna/clinicalmind.db"
    ) -> Optional[Dict[str, Any]]:
        """Retrieves optimized hyperparameter settings from SQLite registry database.

        Args:
            model_name: Name of target model wrapper.
            dataset_name: Identifier of target dataset.
            storage_path: SQLite DB path.

        Returns:
            Dict[str, Any] or None: Best parameter dictionary if exists, else None.
        """
        # Align naming formats
        model_key = model_name.lower().replace("_", "").replace("-", "")
        known_models = ["xgboost", "lightgbm", "random_forest", "tabnet", "mlp", "lstm"]
        resolved_key = model_name
        for m in known_models:
            if m.replace("_", "") == model_key:
                resolved_key = m
                break

        study_name = f"{dataset_name}_{resolved_key}"
        try:
            study = optuna.load_study(study_name=study_name, storage=storage_path)
            return study.best_params
        except Exception as e:
            logger.debug(f"Study loading from storage failed (perhaps it doesn't exist yet): {e}")
            return None

    # --- Plotting ---
    @staticmethod
    def generate_optuna_plots(
        study: optuna.Study,
        dataset_name: str,
        model_name: str,
        output_dir: str
    ) -> None:
        """Generates Optimization plots for the tuned study.

        Saves history, parameter importances, and parallel coordinate plots to PNG files.

        Args:
            study: The finished study object.
            dataset_name: Evaluated dataset name.
            model_name: Evaluated model name.
            output_dir: Path to directory where images should be saved.
        """
        os.makedirs(output_dir, exist_ok=True)
        base_filename = f"{dataset_name}_{model_name}"

        # 1. Optimization history
        try:
            vis.plot_optimization_history(study)
            plt.title(f"{dataset_name} {model_name} - Optimization History")
            plt.tight_layout()
            dest = os.path.join(output_dir, f"{base_filename}_optuna_history.png")
            plt.savefig(dest, dpi=150)
            plt.close()
            logger.info(f"Saved optimization history plot to {dest}")
        except Exception as e:
            logger.warning(f"Optimization history plot generation failed: {e}")

        # 2. Parameter importances
        try:
            vis.plot_param_importances(study)
            plt.title(f"{dataset_name} {model_name} - Param Importances")
            plt.tight_layout()
            dest = os.path.join(output_dir, f"{base_filename}_optuna_importances.png")
            plt.savefig(dest, dpi=150)
            plt.close()
            logger.info(f"Saved parameter importances plot to {dest}")
        except Exception as e:
            logger.warning(f"Parameter importances plot generation failed: {e}")

        # 3. Parallel coordinate
        try:
            vis.plot_parallel_coordinate(study)
            plt.title(f"{dataset_name} {model_name} - Parallel Coordinates")
            plt.tight_layout()
            dest = os.path.join(output_dir, f"{base_filename}_optuna_parallel.png")
            plt.savefig(dest, dpi=150)
            plt.close()
            logger.info(f"Saved parallel coordinate plot to {dest}")
        except Exception as e:
            logger.warning(f"Parallel coordinate plot generation failed: {e}")

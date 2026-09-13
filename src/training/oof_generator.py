import os
import json
import inspect
import warnings
from typing import Dict, Tuple, Any, List, Optional, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.tabnet_model import ClinicalTabNet
from src.training.trainer import ClinicalTrainer
from src.training.data_loaders import SequenceDataset
from src.utils.logger import get_logger

logger = get_logger()


class OOFGenerator:
    """Generates out-of-fold (OOF) predictions from level-0 models for stack-ensembling."""

    def __init__(
        self,
        dataset_name: str,
        X: Any,
        y: Any,
        n_splits: int = 5,
        random_state: int = 42
    ) -> None:
        """Initializes the OOFGenerator.

        Args:
            dataset_name: Identifier of the dataset.
            X: Input features (Pandas DataFrame, Numpy Array, etc.).
            y: Target labels.
            n_splits: Number of CV folds.
            random_state: Random state seed for StratifiedKFold.
        """
        self.dataset_name = dataset_name
        self.feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else None
        
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        
        self.n_splits = n_splits
        self.random_state = random_state
        self.skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def _fit_pytorch_model(
        self,
        model: nn.Module,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        model_name: str
    ) -> nn.Module:
        """Fits PyTorch nn.Module wrapper with internal trainer."""
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        train_dataset = SequenceDataset(X_tr, y_tr)
        val_dataset = SequenceDataset(X_va, y_va)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
        
        # Calculate BCE positive weight
        num_pos = int(np.sum(y_tr))
        num_neg = len(y_tr) - num_pos
        pos_weight_val = num_neg / num_pos if num_pos > 0 else 1.0
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=torch.device(device)))
        
        epochs = 2 if "PYTEST_CURRENT_TEST" in os.environ else 20
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        trainer = ClinicalTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            scheduler=scheduler,
            device=device
        )
        
        temp_chk = f"data/processed/models/temp_{self.dataset_name}_{model_name}.pt"
        os.makedirs(os.path.dirname(temp_chk), exist_ok=True)
        
        trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            patience=5,
            checkpoint_path=temp_chk
        )
        
        if os.path.exists(temp_chk):
            model.load_state_dict(torch.load(temp_chk, map_location=device, weights_only=True))
            try:
                os.remove(temp_chk)
            except Exception:
                pass
        return model

    def _predict_proba_pytorch(self, model: nn.Module, X_data: np.ndarray) -> np.ndarray:
        """Predicts probabilities from PyTorch model wrapper."""
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model.eval()
        dataset = SequenceDataset(X_data, np.zeros(len(X_data)))
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        all_probs = []
        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                
                if logits.ndim == 2 and logits.shape[1] == 1:
                    probs = torch.sigmoid(logits).squeeze(-1)
                elif logits.ndim == 2 and logits.shape[1] == 2:
                    probs = torch.softmax(logits, dim=1)[:, 1]
                elif logits.ndim == 2 and logits.shape[1] > 2:
                    probs = torch.softmax(logits, dim=1)
                else:
                    probs = torch.sigmoid(logits)
                all_probs.append(probs.cpu().numpy())
        return np.concatenate(all_probs)

    def generate_oof_for_model(
        self,
        model_name: str,
        model_class: Any,
        model_kwargs: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Any]:
        """Generates out-of-fold predictions and fits a final model on the full data.

        Args:
            model_name: Name of the model (e.g. 'XGBoost').
            model_class: Model class constructor (e.g. ClinicalXGBoost).
            model_kwargs: Optional parameters for the model instantiation.

        Returns:
            Tuple[np.ndarray, Any]: (oof_predictions, full_model)
        """
        if model_kwargs is None:
            model_kwargs = {}
        
        # Inject dataset_name if accepted by the class wrapper __init__
        sig = inspect.signature(model_class.__init__)
        actual_kwargs = model_kwargs.copy()
        if "dataset_name" in sig.parameters and "dataset_name" not in actual_kwargs:
            actual_kwargs["dataset_name"] = self.dataset_name
            
        n_classes = len(np.unique(self.y))
        is_pytorch = issubclass(model_class, nn.Module)
        
        if n_classes > 2:
            oof_predictions = np.zeros((self.X.shape[0], n_classes))
        else:
            oof_predictions = np.zeros(self.X.shape[0])
            
        filled_indices = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(self.skf.split(self.X, self.y)):
            # 1. Instantiate fresh model wrapper
            model = model_class(**actual_kwargs)
            
            X_tr_fold, y_tr_fold = self.X[train_idx], self.y[train_idx]
            X_va_fold, y_va_fold = self.X[val_idx], self.y[val_idx]
            
            # 2. Fit fold model
            if is_pytorch:
                model = self._fit_pytorch_model(model, X_tr_fold, y_tr_fold, X_va_fold, y_va_fold, f"{model_name}_fold{fold_idx}")
                fold_preds = self._predict_proba_pytorch(model, X_va_fold)
            elif model_name.lower() == "tabnet" or issubclass(model_class, ClinicalTabNet):
                # TabNet requires X_val, y_val validation split
                from sklearn.model_selection import train_test_split
                
                # Flatten 3D sequence features to 2D for classical TabNet
                X_tr_fold_proc = X_tr_fold.reshape(X_tr_fold.shape[0], -1) if X_tr_fold.ndim == 3 else X_tr_fold
                X_va_fold_proc = X_va_fold.reshape(X_va_fold.shape[0], -1) if X_va_fold.ndim == 3 else X_va_fold
                
                if self.feature_names is not None and X_tr_fold_proc.shape[1] == len(self.feature_names):
                    X_tr_df = pd.DataFrame(X_tr_fold_proc, columns=self.feature_names)
                else:
                    cols = [f"f{i}" for i in range(X_tr_fold_proc.shape[1])]
                    X_tr_df = pd.DataFrame(X_tr_fold_proc, columns=cols)
                y_tr_ser = pd.Series(y_tr_fold)
                
                if len(np.unique(y_tr_fold)) > 1:
                    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
                        X_tr_df, y_tr_ser, test_size=0.1, random_state=self.random_state, stratify=y_tr_ser
                    )
                else:
                    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
                        X_tr_df, y_tr_ser, test_size=0.1, random_state=self.random_state
                    )
                    
                max_epochs = 2 if "PYTEST_CURRENT_TEST" in os.environ else 50
                batch_size = min(256, len(X_tr_sub))
                model.fit(
                    X_train=X_tr_sub,
                    y_train=y_tr_sub,
                    X_val=X_val_sub,
                    y_val=y_val_sub,
                    max_epochs=max_epochs,
                    patience=10,
                    batch_size=batch_size
                )
                
                if self.feature_names is not None and X_va_fold_proc.shape[1] == len(self.feature_names):
                    X_va_df = pd.DataFrame(X_va_fold_proc, columns=self.feature_names)
                else:
                    cols = [f"f{i}" for i in range(X_va_fold_proc.shape[1])]
                    X_va_df = pd.DataFrame(X_va_fold_proc, columns=cols)
                    
                fold_preds = model.predict_proba(X_va_df)
                if fold_preds.ndim == 2 and fold_preds.shape[1] > 1 and n_classes <= 2:
                    fold_preds = fold_preds[:, 1]
            else:
                X_tr_fold_proc = X_tr_fold.reshape(X_tr_fold.shape[0], -1) if X_tr_fold.ndim == 3 else X_tr_fold
                X_va_fold_proc = X_va_fold.reshape(X_va_fold.shape[0], -1) if X_va_fold.ndim == 3 else X_va_fold
                
                if self.feature_names is not None and X_tr_fold_proc.shape[1] == len(self.feature_names):
                    X_tr_df = pd.DataFrame(X_tr_fold_proc, columns=self.feature_names)
                    X_va_df = pd.DataFrame(X_va_fold_proc, columns=self.feature_names)
                else:
                    cols = [f"f{i}" for i in range(X_tr_fold_proc.shape[1])]
                    X_tr_df = pd.DataFrame(X_tr_fold_proc, columns=cols)
                    X_va_df = pd.DataFrame(X_va_fold_proc, columns=cols)
                    
                y_tr_ser = pd.Series(y_tr_fold)
                model.fit(X_tr_df, y_tr_ser)
                
                fold_preds = model.predict_proba(X_va_df)
                if fold_preds.ndim == 2 and fold_preds.shape[1] > 1 and n_classes <= 2:
                    fold_preds = fold_preds[:, 1]
            
            oof_predictions[val_idx] = fold_preds
            filled_indices.extend(val_idx)
            
            # Calculate OOF AUC so far
            try:
                if len(np.unique(self.y[filled_indices])) > 1:
                    if n_classes > 2:
                        auc_so_far = float(roc_auc_score(
                            self.y[filled_indices],
                            oof_predictions[filled_indices],
                            multi_class='ovr',
                            average='macro'
                        ))
                    else:
                        auc_so_far = float(roc_auc_score(self.y[filled_indices], oof_predictions[filled_indices]))
                else:
                    auc_so_far = 0.5
            except Exception:
                auc_so_far = 0.5
                
            logger.info(f"Fold {fold_idx+1}/{self.n_splits} | {model_name} | OOF AUC so far: {auc_so_far:.3f}")
            
        # 3. Fit final model on full training data
        full_model = model_class(**actual_kwargs)
        if is_pytorch:
            from sklearn.model_selection import train_test_split
            if len(np.unique(self.y)) > 1:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    self.X, self.y, test_size=0.1, random_state=self.random_state, stratify=self.y
                )
            else:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    self.X, self.y, test_size=0.1, random_state=self.random_state
                )
            full_model = self._fit_pytorch_model(full_model, X_tr, y_tr, X_va, y_va, f"{model_name}_full")
        elif model_name.lower() == "tabnet" or issubclass(model_class, ClinicalTabNet):
            from sklearn.model_selection import train_test_split
            X_full_proc = self.X.reshape(self.X.shape[0], -1) if self.X.ndim == 3 else self.X
            if self.feature_names is not None and X_full_proc.shape[1] == len(self.feature_names):
                X_df = pd.DataFrame(X_full_proc, columns=self.feature_names)
            else:
                cols = [f"f{i}" for i in range(X_full_proc.shape[1])]
                X_df = pd.DataFrame(X_full_proc, columns=cols)
            y_ser = pd.Series(self.y)
            
            if len(np.unique(self.y)) > 1:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    X_df, y_ser, test_size=0.1, random_state=self.random_state, stratify=y_ser
                )
            else:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    X_df, y_ser, test_size=0.1, random_state=self.random_state
                )
            max_epochs = 2 if "PYTEST_CURRENT_TEST" in os.environ else 50
            batch_size = min(256, len(X_tr))
            full_model.fit(
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
                max_epochs=max_epochs,
                patience=10,
                batch_size=batch_size
            )
        else:
            X_full_proc = self.X.reshape(self.X.shape[0], -1) if self.X.ndim == 3 else self.X
            if self.feature_names is not None and X_full_proc.shape[1] == len(self.feature_names):
                X_df = pd.DataFrame(X_full_proc, columns=self.feature_names)
            else:
                cols = [f"f{i}" for i in range(X_full_proc.shape[1])]
                X_df = pd.DataFrame(X_full_proc, columns=cols)
            y_ser = pd.Series(self.y)
            full_model.fit(X_df, y_ser)
            
        return oof_predictions, full_model

    def generate_all_oof(
        self,
        level0_models: Dict[str, Tuple[Any, Dict[str, Any]]],
        X_test: Any,
        y_test: Any
    ) -> Dict[str, Any]:
        """Generates OOF predictions and test predictions for all level-0 models.

        Args:
            level0_models: Dict mapping model names to Tuple (model_class, model_kwargs).
            X_test: Test features.
            y_test: Test labels.

        Returns:
            Dict containing oof_train, test_preds, oof_auc_per_model, and fitted_models.
        """
        n_train = len(self.X)
        n_test = len(X_test)
        n_classes = len(np.unique(self.y))
        
        oof_train = pd.DataFrame(index=range(n_train))
        test_preds = pd.DataFrame(index=range(n_test))
        fitted_models = {}
        oof_auc_per_model = {}
        
        for model_name, (model_class, model_kwargs) in level0_models.items():
            logger.info(f"Generating OOF predictions for model: {model_name}")
            
            oof_preds, full_model = self.generate_oof_for_model(model_name, model_class, model_kwargs)
            fitted_models[model_name] = full_model
            
            is_pytorch = issubclass(model_class, nn.Module)
            if is_pytorch:
                test_p = self._predict_proba_pytorch(full_model, X_test)
            else:
                X_test_proc = X_test.reshape(X_test.shape[0], -1) if X_test.ndim == 3 else X_test
                if self.feature_names is not None and X_test_proc.shape[1] == len(self.feature_names):
                    X_test_df = pd.DataFrame(X_test_proc, columns=self.feature_names)
                else:
                    cols = [f"f{i}" for i in range(X_test_proc.shape[1])]
                    X_test_df = pd.DataFrame(X_test_proc, columns=cols)
                test_p = full_model.predict_proba(X_test_df)
                if test_p.ndim == 2 and test_p.shape[1] > 1 and n_classes <= 2:
                    test_p = test_p[:, 1]
            
            if n_classes > 2:
                oof_train[model_name] = [list(r) for r in oof_preds]
                test_preds[model_name] = [list(r) for r in test_p]
            else:
                oof_train[model_name] = oof_preds
                test_preds[model_name] = test_p
                
        # Validate OOF quality and log
        self.validate_oof_quality(oof_train, self.y, level0_models)
        
        # Compute final OOF AUC report dict
        for model_name in level0_models.keys():
            preds = oof_train[model_name].values
            if n_classes > 2:
                preds_array = np.array([np.array(p) for p in preds])
                try:
                    auc = float(roc_auc_score(self.y, preds_array, multi_class='ovr', average='macro'))
                except Exception:
                    auc = 0.5
            else:
                try:
                    auc = float(roc_auc_score(self.y, preds))
                except Exception:
                    auc = 0.5
            oof_auc_per_model[model_name] = auc
            
        # Save to disk
        out_dir = "data/processed/ensemble"
        os.makedirs(out_dir, exist_ok=True)
        
        oof_train.to_csv(f"{out_dir}/{self.dataset_name}_oof_train.csv", index=False)
        test_preds.to_csv(f"{out_dir}/{self.dataset_name}_test_preds.csv", index=False)
        with open(f"{out_dir}/{self.dataset_name}_oof_auc_report.json", "w") as f:
            json.dump(oof_auc_per_model, f, indent=4)
            
        return {
            "oof_train": oof_train,
            "test_preds": test_preds,
            "oof_auc_per_model": oof_auc_per_model,
            "fitted_models": fitted_models
        }

    def validate_oof_quality(
        self,
        oof_train: pd.DataFrame,
        y_train: np.ndarray,
        level0_models: dict
    ) -> None:
        """Validates the quality of out-of-fold predictions."""
        y_train = np.asarray(y_train)
        n_classes = len(np.unique(y_train))
        
        logger.info("Validating out-of-fold predictions quality...")
        for model_name in level0_models.keys():
            preds = oof_train[model_name].values
            if n_classes > 2:
                preds_array = np.array([np.array(p) for p in preds])
                try:
                    auc = float(roc_auc_score(y_train, preds_array, multi_class='ovr', average='macro'))
                except Exception:
                    auc = 0.5
            else:
                try:
                    auc = float(roc_auc_score(y_train, preds))
                except Exception:
                    auc = 0.5
                    
            logger.info(f"Model: {model_name} | OOF AUC: {auc:.4f}")
            if auc < 0.5:
                warnings.warn(
                    f"Warning: Out-of-fold predictions for {model_name} are poor (OOF AUC = {auc:.4f} < 0.5). "
                    "The model might be broken or poorly trained.",
                    UserWarning
                )

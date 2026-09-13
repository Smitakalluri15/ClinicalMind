import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Optional, Any, Dict, Union, Tuple
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

from src.models.base import ClinicalBaseModel
from src.utils.logger import get_logger

logger = get_logger()


class ClinicalStackingEnsemble(ClinicalBaseModel):
    """ClinicalStackingEnsemble wraps a stacking meta-learner (Logistic Regression or LightGBM)

    to combine level-0 predictions.
    """

    def __init__(
        self,
        dataset_name: str,
        meta_learner: str = "logistic",
        level0_model_names: Optional[List[str]] = None
    ) -> None:
        """Initializes the stacking ensemble.

        Args:
            dataset_name: Unique identifier of the dataset.
            meta_learner: Meta-learner algorithm, 'logistic' or 'lightgbm'.
            level0_model_names: List of level-0 model names.
        """
        self.dataset_name = dataset_name
        self.meta_learner = meta_learner.lower()
        self.level0_model_names = level0_model_names if level0_model_names else []
        self.is_trained = False
        self.unpacked_feature_names: List[str] = []
        self.classes_: Optional[np.ndarray] = None
        self.standalone_auc_dict: Dict[str, float] = {}

        if self.meta_learner == "logistic":
            self.model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        elif self.meta_learner == "lightgbm":
            self.model = lgb.LGBMClassifier(
                n_estimators=100,
                num_leaves=15,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
                verbosity=-1
            )
        else:
            raise ValueError(f"Unsupported meta_learner: {meta_learner}. Choose 'logistic' or 'lightgbm'.")

    def _unpack_meta_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Expands multiclass probability list/array columns into separate columns."""
        unpacked_cols = []
        for col in self.level0_model_names:
            if col not in df.columns:
                continue
            series = df[col]
            sample = series.iloc[0]
            if isinstance(sample, (list, np.ndarray)):
                expanded = pd.DataFrame(series.tolist(), index=df.index)
                expanded.columns = [f"{col}_class_{i}" for i in range(expanded.shape[1])]
                unpacked_cols.append(expanded)
            else:
                unpacked_cols.append(series)
        
        if not unpacked_cols:
            return pd.DataFrame(index=df.index)
        return pd.concat(unpacked_cols, axis=1)

    def fit(
        self,
        oof_train: pd.DataFrame,
        y_train: Any,
        standalone_auc_dict: Optional[Dict[str, float]] = None
    ) -> "ClinicalStackingEnsemble":
        """Fits the meta-learner on the level-0 OOF predictions.

        Args:
            oof_train: Out-of-fold level-0 predictions.
            y_train: Target labels.
            standalone_auc_dict: Standalone model OOF AUC dictionary for reporting.

        Returns:
            self: The fitted stacking ensemble instance.
        """
        logger.info(f"Fitting ClinicalStackingEnsemble ({self.meta_learner}) for dataset: {self.dataset_name}")
        
        if standalone_auc_dict:
            self.standalone_auc_dict = standalone_auc_dict
            
        y_train_arr = np.asarray(y_train)
        self.classes_ = np.unique(y_train_arr)
        
        # Determine level0 model names from oof_train if empty
        if not self.level0_model_names:
            self.level0_model_names = list(oof_train.columns)
            
        # Unpack predictions into numeric 2D feature matrix
        df_unpacked = self._unpack_meta_features(oof_train)
        self.unpacked_feature_names = list(df_unpacked.columns)
        
        self.model.fit(df_unpacked, y_train_arr)
        self.is_trained = True
        return self

    def predict(self, test_preds: pd.DataFrame) -> np.ndarray:
        """Predicts class labels.

        Args:
            test_preds: Level-0 model test-set predictions.

        Returns:
            np.ndarray: Predicted labels.
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        df_unpacked = self._unpack_meta_features(test_preds)
        return self.model.predict(df_unpacked)

    def predict_proba(self, test_preds: pd.DataFrame) -> np.ndarray:
        """Predicts class probabilities.

        Args:
            test_preds: Level-0 model test-set predictions.

        Returns:
            np.ndarray: Probability matrix.
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        df_unpacked = self._unpack_meta_features(test_preds)
        return self.model.predict_proba(df_unpacked)

    def get_feature_importances(self) -> pd.Series:
        """Retrieves raw feature importances/coefficients of the meta-learner."""
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
            
        if self.meta_learner == "logistic":
            # absolute coefficients averaged across output classes
            weights = np.mean(np.abs(self.model.coef_), axis=0)
        else:
            weights = self.model.feature_importances_
            
        return pd.Series(weights, index=self.unpacked_feature_names)

    def get_level0_weights_report(self) -> pd.DataFrame:
        """Compiles a report showing the weight/importance contribution of each level-0 model.

        Returns:
            pd.DataFrame: Table with columns level0_model, weight_in_ensemble,
                          standalone_oof_auc, contribution_rank.
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
            
        feat_imp = self.get_feature_importances()
        rows = []
        
        for col in self.level0_model_names:
            # Aggregate weights for unpacked features belonging to this level-0 model
            matching_idx = [i for i, name in enumerate(self.unpacked_feature_names)
                            if name == col or name.startswith(f"{col}_class_")]
            if matching_idx:
                weight = float(np.sum(feat_imp.values[matching_idx]))
            else:
                weight = 0.0
                
            standalone_auc = self.standalone_auc_dict.get(col, 0.5)
            rows.append({
                "level0_model": col,
                "weight_in_ensemble": weight,
                "standalone_oof_auc": standalone_auc
            })
            
        df_report = pd.DataFrame(rows)
        df_report = df_report.sort_values(by="weight_in_ensemble", ascending=False).reset_index(drop=True)
        df_report["contribution_rank"] = range(1, len(df_report) + 1)
        
        return df_report

    def save(self, path: str) -> None:
        """Saves the stacking ensemble model to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved ClinicalStackingEnsemble model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalStackingEnsemble":
        """Loads a ClinicalStackingEnsemble model from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Ensemble model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded ClinicalStackingEnsemble model from {path}")
        return instance

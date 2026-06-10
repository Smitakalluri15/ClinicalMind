import os
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer, SimpleImputer

from src.utils.logger import get_logger

logger = get_logger()


class ClinicalImputer(BaseEstimator, TransformerMixin):
    """A clinical-aware data imputation module that applies customized strategies

    depending on the clinical feature group (vitals, labs, or categorical).
    """

    def __init__(
        self,
        strategy: str = "knn",
        n_neighbors: int = 5,
        vital_features: Optional[List[str]] = None,
        lab_features: Optional[List[str]] = None
    ) -> None:
        """Initializes the ClinicalImputer.

        Args:
            strategy: Imputation strategy for other continuous features ('knn', 'median', or 'mean').
            n_neighbors: Number of neighbors for KNNImputer.
            vital_features: List of feature names or substrings to treat as vitals (imputed via KNN).
            lab_features: List of feature names or substrings to treat as labs (imputed via Median).
        """
        self.strategy = strategy
        self.n_neighbors = n_neighbors
        self.vital_features = vital_features
        self.lab_features = lab_features

        # Placeholders for fitted estimators
        self.knn_imputer_: Optional[KNNImputer] = None
        self.median_imputer_: Optional[SimpleImputer] = None
        self.cat_imputer_: Optional[SimpleImputer] = None

        # Attributes populated during fit()
        self.all_columns_: List[str] = []
        self.dtypes_: Dict[str, Any] = {}
        self.vital_cols_: List[str] = []
        self.lab_cols_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.other_continuous_cols_: List[str] = []
        self.knn_cols_: List[str] = []
        self.median_cols_: List[str] = []
        self.stats_: Dict[str, Dict[str, Any]] = {}
        self.imputation_report_: Optional[pd.DataFrame] = None

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ClinicalImputer":
        """Fits separate imputers for each clinical feature group.

        Args:
            X: Input DataFrame with missing values.
            y: Ignored target parameter.

        Returns:
            ClinicalImputer: The fitted imputer instance.
        """
        logger.info("Fitting ClinicalImputer...")
        self.all_columns_ = list(X.columns)
        self.dtypes_ = X.dtypes.to_dict()

        self.vital_cols_ = []
        self.lab_cols_ = []
        self.categorical_cols_ = []
        self.other_continuous_cols_ = []

        # 1. Group columns based on data types and substring matching
        for col in self.all_columns_:
            dtype = X[col].dtype
            if dtype == object or dtype.name == "category" or dtype == bool:
                self.categorical_cols_.append(col)
            else:
                # Numeric continuous column
                # Support substring matching for MIMIC hourly columns (e.g. 'vital_')
                is_vital = self.vital_features is not None and any(
                    vf in col for vf in self.vital_features
                )
                is_lab = self.lab_features is not None and any(
                    lf in col for lf in self.lab_features
                )

                if is_vital:
                    self.vital_cols_.append(col)
                elif is_lab:
                    self.lab_cols_.append(col)
                else:
                    self.other_continuous_cols_.append(col)

        # 2. Determine target groups for each imputer type
        # Vitals are always imputed via KNN. If strategy='knn', other continuous features use KNN too.
        self.knn_cols_ = self.vital_cols_ + (
            self.other_continuous_cols_ if self.strategy == "knn" else []
        )
        
        # Labs are always imputed via Median. If strategy != 'knn', other continuous features use Median.
        self.median_cols_ = self.lab_cols_ + (
            [] if self.strategy == "knn" else self.other_continuous_cols_
        )
        
        self.cat_cols_ = self.categorical_cols_

        # Identify columns that are 100% missing in training data (cannot be fit/imputed)
        self.all_missing_cols_ = [col for col in self.all_columns_ if X[col].isnull().all()]

        self.knn_cols_fit_ = [col for col in self.knn_cols_ if col not in self.all_missing_cols_]
        self.median_cols_fit_ = [col for col in self.median_cols_ if col not in self.all_missing_cols_]
        self.cat_cols_fit_ = [col for col in self.cat_cols_ if col not in self.all_missing_cols_]

        # 3. Fit separate imputer objects
        if self.knn_cols_fit_:
            self.knn_imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
            self.knn_imputer_.fit(X[self.knn_cols_fit_])

        if self.median_cols_fit_:
            self.median_imputer_ = SimpleImputer(strategy="median")
            self.median_imputer_.fit(X[self.median_cols_fit_])

        if self.cat_cols_fit_:
            self.cat_imputer_ = SimpleImputer(strategy="most_frequent")
            self.cat_imputer_.fit(X[self.cat_cols_fit_])

        # 4. Compute and store per-feature statistics
        self.stats_ = {}
        for col in self.all_columns_:
            missing_rate = float(X[col].isnull().mean())
            
            if col in self.cat_cols_:
                mean_before = None
                imputer_type = "Mode (Categorical)"
            elif col in self.knn_cols_:
                mean_before = float(X[col].mean())
                imputer_type = f"KNN (k={self.n_neighbors})"
            else:
                mean_before = float(X[col].mean())
                imputer_type = "Median"

            self.stats_[col] = {
                "mean_before": mean_before,
                "missing_rate": missing_rate,
                "imputer_type": imputer_type
            }

        # Log imputation mapping to ClinicalMind logger
        logger.info("ClinicalImputer Fit complete. Feature mappings and missingness rates:")
        for col, col_stats in self.stats_.items():
            mean_str = f"{col_stats['mean_before']:.3f}" if col_stats['mean_before'] is not None else "N/A"
            logger.info(
                f"  - Feature: '{col}' | Missing Rate: {col_stats['missing_rate']:.2%} | "
                f"Imputer: {col_stats['imputer_type']} | Mean Before: {mean_str}"
            )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Applies fitted imputers to fill missing values in X.

        Args:
            X: Input DataFrame with missing values.

        Returns:
            pd.DataFrame: Imputed DataFrame with preserved columns, indexes, and dtypes.

        Raises:
            ValueError: If the imputed output DataFrame still contains NaN values.
        """
        X_imputed = X.copy()

        # Apply transformations using fitted estimators on non-missing columns
        if self.knn_cols_fit_ and self.knn_imputer_ is not None:
            X_imputed[self.knn_cols_fit_] = self.knn_imputer_.transform(X[self.knn_cols_fit_])

        if self.median_cols_fit_ and self.median_imputer_ is not None:
            X_imputed[self.median_cols_fit_] = self.median_imputer_.transform(X[self.median_cols_fit_])

        if self.cat_cols_fit_ and self.cat_imputer_ is not None:
            X_imputed[self.cat_cols_fit_] = self.cat_imputer_.transform(X[self.cat_cols_fit_])

        # Cast column data types back to their original dtypes
        for col in self.all_columns_:
            if col in ["BPMeds", "male", "currentSmoker", "prevalentStroke", "prevalentHyp", "diabetes"]:
                X_imputed[col] = X_imputed[col].round().astype(int)
            else:
                X_imputed[col] = X_imputed[col].astype(self.dtypes_[col])

        # 5. Generate and store the imputation report
        report_rows = []
        for col in self.all_columns_:
            missing_mask = X[col].isnull()
            missing_before = int(missing_mask.sum())
            missing_after = int(X_imputed[col].isnull().sum())

            # Find mean value imputed for filled values
            if missing_before > 0:
                imputed_vals = X_imputed.loc[missing_mask, col]
                if col not in self.cat_cols_:
                    mean_imputed = float(imputed_vals.mean())
                else:
                    # Categorical mode / typical imputed value
                    mean_imputed = str(imputed_vals.iloc[0])
            else:
                mean_imputed = 0.0 if col not in self.cat_cols_ else "N/A"

            strategy = self.stats_[col]["imputer_type"]

            report_rows.append({
                "feature_name": col,
                "missing_before": missing_before,
                "missing_after": missing_after,
                "strategy_used": strategy,
                "mean_imputed_value": mean_imputed
            })

        self.imputation_report_ = pd.DataFrame(report_rows)

        # 6. Post-transform validation step
        nan_counts = X_imputed.isnull().sum()
        if nan_counts.sum() > 0:
            cols_with_nan = nan_counts[nan_counts > 0].to_dict()
            raise ValueError(
                f"Validation failed: ClinicalImputer output still contains missing values. "
                f"Columns affected: {cols_with_nan}"
            )

        return X_imputed

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Helper to fit and immediately transform a DataFrame."""
        return self.fit(X, y).transform(X)

    def get_imputation_report(self) -> pd.DataFrame:
        """Returns a summary report DataFrame of features and their imputation metadata.

        Returns:
            pd.DataFrame: Imputation summary report.
        """
        if self.imputation_report_ is None:
            raise ValueError("Imputation report is not available. Run transform() first.")
        return self.imputation_report_

    # --- Dataset-Specific Class Factory Methods ---

    @classmethod
    def for_pima(cls, strategy: str = "knn", n_neighbors: int = 5) -> "ClinicalImputer":
        """Pre-configures vital and lab feature lists for the PIMA Indians Diabetes dataset."""
        vital_features = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "BMI", "Age"]
        lab_features = ["Insulin", "DiabetesPedigreeFunction"]
        return cls(
            strategy=strategy,
            n_neighbors=n_neighbors,
            vital_features=vital_features,
            lab_features=lab_features
        )

    @classmethod
    def for_uci_heart(cls, strategy: str = "knn", n_neighbors: int = 5) -> "ClinicalImputer":
        """Pre-configures vital and lab feature lists for the UCI Heart Disease dataset."""
        vital_features = ["age", "sex", "cp", "trestbps", "thalach", "exang", "oldpeak", "slope"]
        lab_features = ["chol", "fbs", "restecg", "ca", "thal"]
        return cls(
            strategy=strategy,
            n_neighbors=n_neighbors,
            vital_features=vital_features,
            lab_features=lab_features
        )

    @classmethod
    def for_framingham(cls, strategy: str = "knn", n_neighbors: int = 5) -> "ClinicalImputer":
        """Pre-configures vital and lab feature lists for the Framingham Heart Study dataset."""
        vital_features = [
            "male", "age", "currentSmoker", "cigsPerDay", "BPMeds",
            "prevalentStroke", "prevalentHyp", "diabetes", "sysBP", "diaBP", "BMI", "heartRate"
        ]
        lab_features = ["totChol", "glucose"]
        return cls(
            strategy=strategy,
            n_neighbors=n_neighbors,
            vital_features=vital_features,
            lab_features=lab_features
        )

    @classmethod
    def for_mimic(cls, strategy: str = "knn", n_neighbors: int = 5) -> "ClinicalImputer":
        """Pre-configures vital and lab feature lists for the MIMIC-IV flat features."""
        # Use substring patterns to map dynamic columns (e.g. vital_220045_h0, lab_50912_mean)
        vital_features = ["vital_", "age_at_admission", "gender_binary", "los"]
        lab_features = ["lab_"]
        return cls(
            strategy=strategy,
            n_neighbors=n_neighbors,
            vital_features=vital_features,
            lab_features=lab_features
        )

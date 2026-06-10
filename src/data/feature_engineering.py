import pickle
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from src.utils.logger import get_logger

logger = get_logger()


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Handles clinical feature engineering, categorical encoding, and continuous scaling

    for all ClinicalMind datasets.
    """

    def __init__(self, dataset_name: Optional[str] = None) -> None:
        # Predefined column configurations per dataset (post-engineering)
        self.PIMA_CONTINUOUS = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age", "glucose_insulin_ratio",
            "bmi_age_interaction", "pregnancy_age_risk"
        ]
        self.PIMA_NOMINAL = ["high_glucose_flag"]
        self.PIMA_ORDINAL = []

        self.UCI_CONTINUOUS = [
            "age", "trestbps", "chol", "thalach", "oldpeak", "chol_age_ratio",
            "max_heart_rate_reserve"
        ]
        self.UCI_NOMINAL = ["sex", "cp", "fbs", "restecg", "exang", "ca", "thal", "angina_exercise_flag"]
        self.UCI_ORDINAL = ["slope"]

        self.FRAMINGHAM_CONTINUOUS = [
            "age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate",
            "glucose", "pack_years", "pulse_pressure"
        ]
        self.FRAMINGHAM_NOMINAL = [
            "male", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp",
            "diabetes", "hypertension_flag"
        ]
        self.FRAMINGHAM_ORDINAL = ["education"]

        # Fitted transformers
        self.scaler_: Optional[StandardScaler] = None
        self.nominal_encoder_: Optional[OneHotEncoder] = None
        self.ordinal_encoder_: Optional[OrdinalEncoder] = None

        # State attributes
        self.dataset_name = dataset_name
        self.dataset_name_: Optional[str] = None
        self.continuous_cols_: List[str] = []
        self.nominal_cols_: List[str] = []
        self.ordinal_cols_: List[str] = []
        self.feature_names_out_: List[str] = []

    def _engineer_features(self, X: pd.DataFrame, dataset_name: Optional[str] = None) -> pd.DataFrame:
        """Applies dataset-specific mathematical and clinical feature engineering rules.

        Args:
            X: Input DataFrame.
            dataset_name: Identifier of the dataset.

        Returns:
            pd.DataFrame: DataFrame containing engineered features.
        """
        if dataset_name is None:
            dataset_name = self.dataset_name_ if self.dataset_name_ else self.dataset_name
        if dataset_name is None:
            raise ValueError("dataset_name must be provided or initialized in the constructor.")
        
        X_eng = X.copy()

        if dataset_name == "pima_indians_diabetes":
            X_eng["glucose_insulin_ratio"] = X_eng["Glucose"] / (X_eng["Insulin"] + 1)
            X_eng["bmi_age_interaction"] = X_eng["BMI"] * X_eng["Age"]
            X_eng["high_glucose_flag"] = (X_eng["Glucose"] > 140).astype(int)
            X_eng["pregnancy_age_risk"] = X_eng["Pregnancies"] * (X_eng["Age"] / 10.0)

        elif dataset_name == "uci_heart_disease":
            X_eng["chol_age_ratio"] = X_eng["chol"] / X_eng["age"]
            X_eng["max_heart_rate_reserve"] = 220 - X_eng["age"] - X_eng["thalach"]
            X_eng["angina_exercise_flag"] = (
                (X_eng["exang"] == 1) & (X_eng["slope"] == 2)
            ).astype(int)

        elif dataset_name == "framingham_heart_study":
            X_eng["pack_years"] = (X_eng["cigsPerDay"] / 20.0) * X_eng["age"]
            X_eng["pulse_pressure"] = X_eng["sysBP"] - X_eng["diaBP"]
            X_eng["hypertension_flag"] = (
                (X_eng["sysBP"] > 140) | (X_eng["diaBP"] > 90)
            ).astype(int)

        elif dataset_name == "mimic_iv":
            # Extract hourly vitals columns
            hr_cols = [c for c in X.columns if "vital_220045_h" in c]
            sysbp_cols = [c for c in X.columns if "vital_220179_h" in c]
            spo2_cols = [c for c in X.columns if "vital_220277_h" in c]

            hr_mean = X_eng[hr_cols].mean(axis=1) if hr_cols else pd.Series(80.0, index=X_eng.index)
            sysbp_mean = X_eng[sysbp_cols].mean(axis=1) if sysbp_cols else pd.Series(120.0, index=X_eng.index)
            spo2_mean = X_eng[spo2_cols].mean(axis=1) if spo2_cols else pd.Series(98.0, index=X_eng.index)

            # 1. shock_index
            X_eng["shock_index"] = hr_mean / (sysbp_mean + 1e-5)
            
            # 2. spo2_hr_ratio
            X_eng["spo2_hr_ratio"] = spo2_mean / (hr_mean + 1e-5)

            # 3. vital_instability_score (sum of CVs across vitals)
            vital_itemids = ["220045", "220277", "223761", "220179", "220180", "220739"]
            instability_score = pd.Series(0.0, index=X_eng.index)
            for itemid in vital_itemids:
                item_cols = [c for c in X.columns if f"vital_{itemid}_h" in c]
                if item_cols:
                    item_mean = X_eng[item_cols].mean(axis=1)
                    item_std = X_eng[item_cols].std(axis=1).fillna(0.0)
                    instability_score += item_std / (item_mean + 1e-5)
            X_eng["vital_instability_score"] = instability_score

        return X_eng

    def fit(
        self, X: pd.DataFrame, dataset_name: Optional[str] = None, y: Optional[pd.Series] = None
    ) -> "ClinicalFeatureEngineer":
        """Learns and configures scalers and encoders for each feature type."""
        # Handle positional arguments from sklearn Pipeline: fit(X, y)
        if isinstance(dataset_name, (pd.Series, np.ndarray, list)):
            y = dataset_name
            dataset_name = None

        if dataset_name is None:
            dataset_name = self.dataset_name
        if dataset_name is None:
            raise ValueError("dataset_name must be provided or initialized in the constructor.")
        self.dataset_name_ = dataset_name
        logger.info(f"Fitting ClinicalFeatureEngineer for dataset: {dataset_name}...")

        # First engineer the raw features
        X_eng = self._engineer_features(X, dataset_name)

        # Map feature types based on dataset configurations
        if dataset_name == "kaggle_symptom_disease":
            self.continuous_cols_ = []
            self.nominal_cols_ = []
            self.ordinal_cols_ = []
            self.KAGGLE_BINARY_COLS = list(X_eng.columns)
            self.feature_names_out_ = list(X_eng.columns)
            logger.info(
                f"ClinicalFeatureEngineer successfully fit (pass-through) for {dataset_name}. "
                f"Features count: {len(self.feature_names_out_)}"
            )
            return self

        if dataset_name == "pima_indians_diabetes":
            self.continuous_cols_ = [c for c in self.PIMA_CONTINUOUS if c in X_eng.columns]
            self.nominal_cols_ = [c for c in self.PIMA_NOMINAL if c in X_eng.columns]
            self.ordinal_cols_ = [c for c in self.PIMA_ORDINAL if c in X_eng.columns]
        elif dataset_name == "uci_heart_disease":
            self.continuous_cols_ = [c for c in self.UCI_CONTINUOUS if c in X_eng.columns]
            self.nominal_cols_ = [c for c in self.UCI_NOMINAL if c in X_eng.columns]
            self.ordinal_cols_ = [c for c in self.UCI_ORDINAL if c in X_eng.columns]
        elif dataset_name == "framingham_heart_study":
            self.continuous_cols_ = [c for c in self.FRAMINGHAM_CONTINUOUS if c in X_eng.columns]
            self.nominal_cols_ = [c for c in self.FRAMINGHAM_NOMINAL if c in X_eng.columns]
            self.ordinal_cols_ = [c for c in self.FRAMINGHAM_ORDINAL if c in X_eng.columns]
        elif dataset_name == "mimic_iv":
            # Continuous: dynamic vitals/labs hourly columns + custom engineered
            self.continuous_cols_ = [
                col for col in X_eng.columns
                if col in ["age_at_admission", "los", "shock_index", "spo2_hr_ratio", "vital_instability_score"]
                or col.startswith("vital_") or col.startswith("lab_")
            ]
            # Nominal: demographic dummies
            self.nominal_cols_ = [
                col for col in X_eng.columns
                if col == "gender_binary" or col.startswith("adm_type_") or col.startswith("insurance_")
            ]
            self.ordinal_cols_ = []
        else:
            # Fallback dynamic sorting for default/unseen datasets
            for col in X_eng.columns:
                if X_eng[col].dtype == object or X_eng[col].dtype.name == "category":
                    self.nominal_cols_.append(col)
                elif X_eng[col].nunique() == 2:
                    self.nominal_cols_.append(col)
                else:
                    self.continuous_cols_.append(col)

        # Fit transformers
        self.feature_names_out_ = []

        if self.continuous_cols_:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(X_eng[self.continuous_cols_])
            self.feature_names_out_.extend(self.continuous_cols_)

        if self.nominal_cols_:
            self.nominal_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.nominal_encoder_.fit(X_eng[self.nominal_cols_])
            nom_feats = list(self.nominal_encoder_.get_feature_names_out(self.nominal_cols_))
            self.feature_names_out_.extend(nom_feats)

        if self.ordinal_cols_:
            self.ordinal_encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            self.ordinal_encoder_.fit(X_eng[self.ordinal_cols_])
            self.feature_names_out_.extend(self.ordinal_cols_)

        logger.info(
            f"ClinicalFeatureEngineer successfully fit. Final engineered features count: "
            f"{len(self.feature_names_out_)}"
        )
        return self

    def transform(self, X: pd.DataFrame, dataset_name: Optional[str] = None) -> pd.DataFrame:
        """Applies feature engineering, scales continuous values, and encodes categoricals."""
        if isinstance(dataset_name, (pd.Series, np.ndarray, list)):
            dataset_name = None

        if dataset_name is None:
            dataset_name = self.dataset_name_ if self.dataset_name_ else self.dataset_name
        if dataset_name is None:
            raise ValueError("dataset_name must be provided or initialized in the constructor.")

        if dataset_name == "kaggle_symptom_disease":
            return X
        X_eng = self._engineer_features(X, dataset_name)

        dfs = []

        # 1. Scale continuous variables
        if self.continuous_cols_ and self.scaler_ is not None:
            scaled_cont = self.scaler_.transform(X_eng[self.continuous_cols_])
            df_cont = pd.DataFrame(
                scaled_cont,
                columns=self.continuous_cols_,
                index=X.index
            )
            dfs.append(df_cont)

        # 2. One-hot encode nominal categories
        if self.nominal_cols_ and self.nominal_encoder_ is not None:
            nom_encoded = self.nominal_encoder_.transform(X_eng[self.nominal_cols_])
            nom_names = list(self.nominal_encoder_.get_feature_names_out(self.nominal_cols_))
            df_nom = pd.DataFrame(
                nom_encoded,
                columns=nom_names,
                index=X.index
            )
            dfs.append(df_nom)

        # 3. Encode ordinal categories
        if self.ordinal_cols_ and self.ordinal_encoder_ is not None:
            ord_encoded = self.ordinal_encoder_.transform(X_eng[self.ordinal_cols_])
            df_ord = pd.DataFrame(
                ord_encoded,
                columns=self.ordinal_cols_,
                index=X.index
            )
            dfs.append(df_ord)

        # Recombine into a single flat feature DataFrame
        if dfs:
            X_transformed = pd.concat(dfs, axis=1)
        else:
            X_transformed = X_eng.copy()

        return X_transformed

    def get_feature_names_out(self) -> List[str]:
        """Returns the list of final feature names output after transform.

        Returns:
            List[str]: List of processed column names.
        """
        return self.feature_names_out_

    def inverse_transform(self, X_scaled: pd.DataFrame, dataset_name: Optional[str] = None) -> pd.DataFrame:
        """Inverts the scaling and categorical encoding to return features to their unscaled states.

        Returns:
            pd.DataFrame: Unscaled engineered DataFrame.
        """
        if isinstance(dataset_name, (pd.Series, np.ndarray, list)):
            dataset_name = None

        if dataset_name is None:
            dataset_name = self.dataset_name_ if self.dataset_name_ else self.dataset_name
        if dataset_name is None:
            raise ValueError("dataset_name must be provided or initialized in the constructor.")

        if dataset_name == "kaggle_symptom_disease":
            return X_scaled
        dfs_unscaled = []

        # 1. Inverse scale continuous variables
        if self.continuous_cols_ and self.scaler_ is not None:
            unscaled_cont = self.scaler_.inverse_transform(X_scaled[self.continuous_cols_])
            df_cont = pd.DataFrame(
                unscaled_cont,
                columns=self.continuous_cols_,
                index=X_scaled.index
            )
            dfs_unscaled.append(df_cont)

        # 2. Inverse one-hot encode nominal categories
        if self.nominal_cols_ and self.nominal_encoder_ is not None:
            nom_names = list(self.nominal_encoder_.get_feature_names_out(self.nominal_cols_))
            unscaled_nom = self.nominal_encoder_.inverse_transform(X_scaled[nom_names])
            df_nom = pd.DataFrame(
                unscaled_nom,
                columns=self.nominal_cols_,
                index=X_scaled.index
            )
            dfs_unscaled.append(df_nom)

        # 3. Inverse encode ordinal categories
        if self.ordinal_cols_ and self.ordinal_encoder_ is not None:
            unscaled_ord = self.ordinal_encoder_.inverse_transform(X_scaled[self.ordinal_cols_])
            df_ord = pd.DataFrame(
                unscaled_ord,
                columns=self.ordinal_cols_,
                index=X_scaled.index
            )
            dfs_unscaled.append(df_ord)

        if dfs_unscaled:
            X_unscaled = pd.concat(dfs_unscaled, axis=1)
        else:
            X_unscaled = X_scaled.copy()

        return X_unscaled

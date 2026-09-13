import os
from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.utils.logger import get_logger

logger = get_logger()


class DatasetLoader:
    """Handles loading and preprocessing for ClinicalMind datasets."""

    def _generate_metadata(self, dataset_name: str, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Generates standard metadata dictionary for the loaded dataset.

        Args:
            dataset_name: The unique identifier for the dataset.
            X: Feature columns.
            y: Target column.

        Returns:
            Dict[str, Any]: Calculated metadata statistics.
        """
        n_samples = int(X.shape[0])
        n_features = int(X.shape[1])
        n_classes = int(y.nunique())

        # Calculate class distribution
        class_counts = y.value_counts().to_dict()
        class_distribution = {str(k): int(v) for k, v in class_counts.items()}

        # Calculate imbalance ratio (minority class / majority class)
        if len(class_counts) >= 2:
            imbalance_ratio = float(min(class_counts.values()) / max(class_counts.values()))
        else:
            imbalance_ratio = 1.0

        # Calculate missing percentages for features (scaled by 100)
        missing_percentages = (X.isnull().mean() * 100).to_dict()

        # Combine X and y to compute overall missing value counts
        target_name = y.name if y.name else "target"
        df_combined = X.copy()
        df_combined[target_name] = y

        missing_value_counts = df_combined.isnull().sum().to_dict()
        missing_value_counts = {k: int(v) for k, v in missing_value_counts.items()}

        return {
            "dataset_name": dataset_name,
            "n_samples": n_samples,
            "n_features": n_features,
            "n_classes": n_classes,
            "class_distribution": class_distribution,
            "imbalance_ratio": imbalance_ratio,
            "missing_percentages": missing_percentages,
            "missing_value_counts": missing_value_counts
        }

    def _find_file(self, folder: Path, candidates: List[str]) -> Path:
        """Helper to locate a dataset file within a folder, falling back to any CSV/data file.

        Args:
            folder: Directory to search.
            candidates: List of preferred filenames.

        Returns:
            Path: The resolved file path.

        Raises:
            FileNotFoundError: If the directory or no suitable file is found.
        """
        if not folder.exists():
            raise FileNotFoundError(f"Directory not found: {folder}")

        for name in candidates:
            p = folder / name
            if p.exists():
                return p

        # Fallback to scanning for csv, data, or txt files
        for ext in ['*.csv', '*.data', '*.txt']:
            matches = list(folder.glob(ext))
            if matches:
                # Prioritize files that aren't secondary metadata/description files
                for match in matches:
                    name_lower = match.name.lower()
                    if 'severity' not in name_lower and 'description' not in name_lower:
                        return match
                return matches[0]

        # Trigger standard FileNotFoundError using the first candidate
        return folder / candidates[0]

    def load_uci_heart_disease(
        self, filepath: str
    ) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Any]]:
        """Loads and preprocesses the UCI Heart Disease dataset.

        Args:
            filepath: Path to the processed.cleveland.data or equivalent file.

        Returns:
            Tuple containing:
                - X (pd.DataFrame): Features.
                - y (pd.Series): Binary target 'num' (recoded >0 to 1).
                - feature_names (List[str]): Feature column names.
                - metadata (Dict[str, Any]): Dataset statistics.

        Raises:
            FileNotFoundError: If the data file is not found.
        """
        logger.info(f"Loading UCI Heart Disease dataset from: {filepath}")
        columns = [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
        ]

        try:
            # Check if file has header or not by inspecting the first line
            with open(filepath, 'r') as f:
                first_line = f.readline()

            has_header = False
            if first_line:
                if any(col in first_line.lower() for col in ["age", "sex", "trestbps", "chol"]):
                    has_header = True

            if has_header:
                df = pd.read_csv(filepath, na_values='?')
                df.columns = [c.strip().lower() for c in df.columns]
                # Filter to only the 14 standard columns
                df = df[columns]
            else:
                df = pd.read_csv(filepath, header=None, names=columns, na_values='?')

            # Convert all columns to numeric, forcing '?' (handled by na_values) or other malformed elements to NaN
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

            # Recode target 'num' (>0 to 1)
            df['num'] = (df['num'] > 0).astype(int)

            X = df.drop(columns=['num'])
            y = df['num']
            feature_names = list(X.columns)
            metadata = self._generate_metadata("uci_heart_disease", X, y)

            logger.info("Successfully loaded UCI Heart Disease dataset.")
            return X, y, feature_names, metadata

        except FileNotFoundError as e:
            logger.error(f"UCI Heart Disease dataset file not found at: {filepath}")
            raise FileNotFoundError(f"UCI Heart Disease dataset file not found: {filepath}") from e
        except Exception as e:
            logger.error(f"Failed to load UCI Heart Disease dataset: {e}")
            raise e

    def load_pima_diabetes(
        self, filepath: str
    ) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Any]]:
        """Loads and preprocesses the PIMA Indians Diabetes dataset.

        Args:
            filepath: Path to the diabetes.csv file.

        Returns:
            Tuple containing:
                - X (pd.DataFrame): Features.
                - y (pd.Series): Binary target 'Outcome'.
                - feature_names (List[str]): Feature column names.
                - metadata (Dict[str, Any]): Dataset statistics.

        Raises:
            FileNotFoundError: If the data file is not found.
        """
        logger.info(f"Loading PIMA Indians Diabetes dataset from: {filepath}")
        try:
            df = pd.read_csv(filepath)

            # Standardize casing of the Outcome column
            if 'Outcome' not in df.columns and 'outcome' in df.columns:
                df = df.rename(columns={'outcome': 'Outcome'})

            # Recode physiologically impossible zeros to NaN
            impossible_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
            for col in impossible_zero_cols:
                if col in df.columns:
                    df[col] = df[col].replace(0, np.nan)

            X = df.drop(columns=['Outcome'])
            y = df['Outcome']
            feature_names = list(X.columns)
            metadata = self._generate_metadata("pima_indians_diabetes", X, y)

            logger.info("Successfully loaded PIMA Indians Diabetes dataset.")
            return X, y, feature_names, metadata

        except FileNotFoundError as e:
            logger.error(f"PIMA Indians Diabetes dataset file not found at: {filepath}")
            raise FileNotFoundError(f"PIMA Indians Diabetes dataset file not found: {filepath}") from e
        except Exception as e:
            logger.error(f"Failed to load PIMA Indians Diabetes dataset: {e}")
            raise e

    def load_framingham(
        self, filepath: str
    ) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Any]]:
        """Loads and preprocesses the Framingham Heart Study dataset.

        Args:
            filepath: Path to the framingham.csv file.

        Returns:
            Tuple containing:
                - X (pd.DataFrame): Features.
                - y (pd.Series): Binary target 'TenYearCHD'.
                - feature_names (List[str]): Feature column names.
                - metadata (Dict[str, Any]): Dataset statistics.

        Raises:
            FileNotFoundError: If the data file is not found.
        """
        logger.info(f"Loading Framingham Heart Study dataset from: {filepath}")
        cols_to_keep = [
            'male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 'BPMeds',
            'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP',
            'diaBP', 'BMI', 'heartRate', 'glucose', 'TenYearCHD'
        ]

        try:
            df = pd.read_csv(filepath)

            # Fix A: Framingham BPMeds binarization
            if 'BPMeds' in df.columns:
                non_binary_values = df['BPMeds'].dropna().unique()
                if any(v not in [0.0, 1.0, 0, 1] for v in non_binary_values):
                    logger.warning(
                        f"Found non-binary values in BPMeds column: {non_binary_values}. "
                        f"Binarizing BPMeds (>0 to 1.0) while preserving NaNs."
                    )
                df.loc[df['BPMeds'].notna(), 'BPMeds'] = (df.loc[df['BPMeds'].notna(), 'BPMeds'] > 0).astype(float)

            # Drop rows where TenYearCHD target is missing/NaN
            df = df.dropna(subset=['TenYearCHD'])

            # Restrict dataset to only the specified columns
            df = df[cols_to_keep]

            X = df.drop(columns=['TenYearCHD'])
            y = df['TenYearCHD'].astype(int)
            feature_names = list(X.columns)
            metadata = self._generate_metadata("framingham_heart_study", X, y)

            logger.info("Successfully loaded Framingham Heart Study dataset.")
            return X, y, feature_names, metadata

        except FileNotFoundError as e:
            logger.error(f"Framingham Heart Study dataset file not found at: {filepath}")
            raise FileNotFoundError(f"Framingham Heart Study dataset file not found: {filepath}") from e
        except Exception as e:
            logger.error(f"Failed to load Framingham Heart Study dataset: {e}")
            raise e

    def load_symptom_disease(
        self, filepath: str
    ) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Any]]:
        """Loads and preprocesses the Kaggle Symptom-Disease classification dataset.

        Args:
            filepath: Path to the symptom-disease dataset CSV file.

        Returns:
            Tuple containing:
                - X (pd.DataFrame): Binary symptom features.
                - y (pd.Series): Target 'prognosis' encoded using LabelEncoder.
                - feature_names (List[str]): List of symptom feature columns.
                - metadata (Dict[str, Any]): Dataset statistics, including the label_encoder object under 'label_encoder' key.

        Raises:
            FileNotFoundError: If the data file is not found.
        """
        logger.info(f"Loading Kaggle Symptom-Disease dataset from: {filepath}")
        try:
            df = pd.read_csv(filepath)

            # Standardize columns to find prognosis target column
            target_col = 'prognosis'
            if target_col not in df.columns:
                for col in df.columns:
                    if col.lower() in ['prognosis', 'disease', 'target']:
                        df = df.rename(columns={col: target_col})
                        break

            if target_col not in df.columns:
                raise KeyError(f"Target column '{target_col}' not found in dataset. Columns: {list(df.columns)}")

            # Clean and strip symptom columns
            symptom_cols = [col for col in df.columns if col != target_col]
            for col in symptom_cols:
                df[col] = df[col].astype(str).str.strip().replace("nan", np.nan).replace("", np.nan)

            # Get list of unique symptoms (non-null)
            melted = df[symptom_cols].melt(value_name="symptom").dropna()
            melted["symptom"] = melted["symptom"].str.strip()
            unique_symptoms = sorted(list(melted[melted["symptom"] != ""]["symptom"].unique()))

            # Construct binary symptom matrix (1 if symptom appears in any row column, 0 otherwise)
            df_indexed = df[symptom_cols].copy()
            df_indexed['row_id'] = df_indexed.index
            melted_indexed = df_indexed.melt(id_vars=['row_id'], value_name='symptom').dropna()
            melted_indexed['symptom'] = melted_indexed['symptom'].str.strip()
            melted_indexed = melted_indexed[melted_indexed['symptom'] != '']
            
            pivot = pd.crosstab(melted_indexed['row_id'], melted_indexed['symptom']).clip(upper=1)
            X = pivot.reindex(df.index, fill_value=0)
            X = X[unique_symptoms]

            # Encode target labels using LabelEncoder
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(df[target_col]), index=df.index, name=target_col)

            # Generate standard metadata and inject the fitted label_encoder
            metadata = self._generate_metadata("kaggle_symptom_disease", X, y)
            metadata["label_encoder"] = le

            logger.info("Successfully loaded Kaggle Symptom-Disease dataset.")
            return X, y, unique_symptoms, metadata

        except FileNotFoundError as e:
            logger.error(f"Kaggle Symptom-Disease dataset file not found at: {filepath}")
            raise FileNotFoundError(f"Kaggle Symptom-Disease dataset file not found: {filepath}") from e
        except Exception as e:
            logger.error(f"Failed to load Kaggle Symptom-Disease dataset: {e}")
            raise e

    def load_all(
        self, data_dir: str
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Any]]]:
        """Loads all four smaller datasets from the specified data directory.

        Args:
            data_dir: Path to the root data directory containing the dataset folders.

        Returns:
            Dict[str, Tuple]: A dictionary mapping dataset names to their loaded
                              (X, y, feature_names, metadata) tuples.
        """
        data_path = Path(data_dir)
        results = {}

        # 1. UCI Heart Disease
        try:
            uci_folder = data_path / "uci_heart_disease"
            uci_file = self._find_file(uci_folder, ["processed.cleveland.data", "heart.csv", "cleveland.data"])
            results["uci_heart_disease"] = self.load_uci_heart_disease(str(uci_file))
        except Exception as e:
            logger.warning(f"Could not load uci_heart_disease: {e}")

        # 2. PIMA Indians Diabetes
        try:
            pima_folder = data_path / "pima_indians_diabetes"
            pima_file = self._find_file(pima_folder, ["diabetes.csv", "pima.csv", "pima-indians-diabetes.csv"])
            results["pima_indians_diabetes"] = self.load_pima_diabetes(str(pima_file))
        except Exception as e:
            logger.warning(f"Could not load pima_indians_diabetes: {e}")

        # 3. Framingham Heart Study
        try:
            framingham_folder = data_path / "framingham_heart_study"
            framingham_file = self._find_file(framingham_folder, ["framingham.csv", "framingham_heart_study.csv"])
            results["framingham_heart_study"] = self.load_framingham(str(framingham_file))
        except Exception as e:
            logger.warning(f"Could not load framingham_heart_study: {e}")

        # 4. Kaggle Symptom-Disease
        try:
            symptom_folder = data_path / "kaggle_symptom_disease"
            symptom_file = self._find_file(symptom_folder, ["dataset.csv", "symptom_disease.csv"])
            results["kaggle_symptom_disease"] = self.load_symptom_disease(str(symptom_file))
        except Exception as e:
            logger.warning(f"Could not load kaggle_symptom_disease: {e}")

        return results

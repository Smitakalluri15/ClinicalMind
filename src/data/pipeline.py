import os
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.data.registry import DatasetRegistry
from src.data.loaders import DatasetLoader
from src.data.imputers import ClinicalImputer
from src.data.feature_engineering import ClinicalFeatureEngineer
from src.utils.logger import get_logger

logger = get_logger()


def select_continuous(df: pd.DataFrame) -> List[str]:
    """Selects continuous columns (numeric columns with more than 2 unique values)."""
    cols = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            # Check unique values count to filter out binary flags (0/1)
            if df[col].nunique() > 2:
                cols.append(col)
    return cols


def select_binary(df: pd.DataFrame) -> List[str]:
    """Selects binary or categorical columns (not continuous)."""
    cont_cols = select_continuous(df)
    return [col for col in df.columns if col not in cont_cols]


class PreprocessingPipeline:
    """A unified preprocessing pipeline that chains imputation, feature engineering,

    and scaling into a single scikit-learn compatible estimator.
    """

    def __init__(self, dataset_name: str, config: Optional[Any] = None) -> None:
        """Initializes the pipeline configuration.

        Args:
            dataset_name: Unique identifier of the dataset.
            config: Optional DatasetConfig object. If not provided, loaded from registry.
        """
        self.dataset_name = dataset_name
        registry = DatasetRegistry()
        self.config = config if config else registry.get_dataset(dataset_name)

        # Pre-configure hyperparameters
        self.strategy = "knn"
        self.n_neighbors = 5
        if dataset_name == "uci_heart_disease":
            self.n_neighbors = 3

        self.pipeline_: Optional[Pipeline] = None
        self.report_: Optional[Dict[str, Any]] = None

    def build(self) -> Pipeline:
        """Constructs the Pipeline steps: Imputer -> Feature Engineer -> Scaler."""
        logger.info(f"Building preprocessing pipeline for {self.dataset_name}...")

        # 1. Instantiate the dataset-specific imputer
        if self.dataset_name == "pima_indians_diabetes":
            imputer = ClinicalImputer.for_pima(strategy=self.strategy, n_neighbors=self.n_neighbors)
        elif self.dataset_name == "uci_heart_disease":
            imputer = ClinicalImputer.for_uci_heart(strategy=self.strategy, n_neighbors=self.n_neighbors)
        elif self.dataset_name == "framingham_heart_study":
            imputer = ClinicalImputer.for_framingham(strategy=self.strategy, n_neighbors=self.n_neighbors)
        elif self.dataset_name == "mimic_iv":
            imputer = ClinicalImputer.for_mimic(strategy=self.strategy, n_neighbors=self.n_neighbors)
        else:
            imputer = ClinicalImputer(strategy=self.strategy, n_neighbors=self.n_neighbors)

        # 2. Instantiate the feature engineer
        engineer = ClinicalFeatureEngineer(dataset_name=self.dataset_name)

        # 3. Create the type-routed ColumnTransformer scaler
        scaler_ct = ColumnTransformer(
            transformers=[
                ("cont_scale", StandardScaler(), select_continuous),
                ("bin_pass", "passthrough", select_binary)
            ]
        )
        
        # Configure the ColumnTransformer to output Pandas DataFrames (Scikit-Learn 1.2+)
        scaler_ct.set_output(transform="pandas")

        # 4. Assemble the Pipeline
        self.pipeline_ = Pipeline(
            steps=[
                ("imputer", imputer),
                ("engineer", engineer),
                ("scaler", scaler_ct)
            ]
        )
        return self.pipeline_

    def fit_transform_and_report(
        self, X: pd.DataFrame, y: pd.Series, dataset_name: str, output_dir: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Runs the pipeline fit_transform step and compiles an analysis report.

        Args:
            X: Input features DataFrame.
            y: Input target Series.
            dataset_name: Dataset identifier.
            output_dir: Path to directory to store reports.

        Returns:
            Tuple[pd.DataFrame, pd.Series]: Preprocessed X and y.
        """
        if self.pipeline_ is None:
            self.build()

        logger.info(f"Executing fit_transform for {dataset_name}...")
        start_time = time.time()

        # Run pipeline fit_transform
        X_transformed = self.pipeline_.fit_transform(X, y)
        elapsed_time = time.time() - start_time

        # Extract stats from components
        imputer = self.pipeline_.named_steps["imputer"]
        imputation_report = imputer.get_imputation_report().to_dict(orient="records")

        engineer = self.pipeline_.named_steps["engineer"]
        engineered_feature_names = engineer.get_feature_names_out()

        # Extract scaling stats from ColumnTransformer
        scaler_ct = self.pipeline_.named_steps["scaler"]
        scaler_model = scaler_ct.named_transformers_["cont_scale"]
        
        scaling_stats = {}
        if hasattr(scaler_model, "mean_") and scaler_model.mean_ is not None:
            scaled_cols = None
            for name, trans, cols in scaler_ct.transformers_:
                if name == "cont_scale":
                    # Evaluate the columns evaluated by the callable selector
                    scaled_cols = cols if isinstance(cols, list) else cols(X_transformed)
                    break
            
            if scaled_cols:
                for col, mean, std in zip(scaled_cols, scaler_model.mean_, scaler_model.scale_):
                    scaling_stats[col] = {
                        "mean": float(mean),
                        "std": float(std)
                    }

        # Build report
        self.report_ = {
            "dataset_name": dataset_name,
            "before_shape": list(X.shape),
            "after_shape": list(X_transformed.shape),
            "imputation_stats": imputation_report,
            "engineered_feature_names": engineered_feature_names,
            "scaling_stats": scaling_stats,
            "elapsed_time_seconds": elapsed_time
        }

        # Auto-log to MLflow if an active run exists
        try:
            import mlflow
            if mlflow.active_run() is not None:
                logger.info("Active MLflow run detected. Auto-logging pipeline parameters and metrics.")
                mlflow.log_params({
                    f"{dataset_name}_pipeline_strategy": self.strategy,
                    f"{dataset_name}_pipeline_n_neighbors": self.n_neighbors
                })
                mlflow.log_metrics({
                    f"{dataset_name}_samples_before": float(X.shape[0]),
                    f"{dataset_name}_features_before": float(X.shape[1]),
                    f"{dataset_name}_samples_after": float(X_transformed.shape[0]),
                    f"{dataset_name}_features_after": float(X_transformed.shape[1]),
                    f"{dataset_name}_preprocessing_time": elapsed_time
                })
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Failed to auto-log to MLflow: {e}")

        return X_transformed, y

    def save(self, path: str) -> None:
        """Serializes the fitted pipeline and saves its report.

        Args:
            path: Target path for the joblib file.
        """
        if self.pipeline_ is None:
            raise ValueError("Pipeline has not been fit/built yet.")

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save pipeline
        joblib.dump(self.pipeline_, save_path)
        logger.info(f"Fitted pipeline saved to {save_path}")

        # Save report JSON alongside the pipeline joblib file
        if self.report_ is not None:
            report_path = save_path.with_suffix(".json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(self.report_, f, indent=2)
            logger.info(f"Preprocessing report saved to {report_path}")

    @classmethod
    def load(cls, path: str) -> "PreprocessingPipeline":
        """Loads a fitted pipeline and its report.

        Args:
            path: Path to the joblib file.

        Returns:
            PreprocessingPipeline: Reloaded wrapper instance.
        """
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Pipeline file not found at: {load_path}")

        # Load raw pipeline
        pipeline = joblib.load(load_path)

        # Retrieve dataset_name
        dataset_name = "unknown"
        if "engineer" in pipeline.named_steps:
            dataset_name = pipeline.named_steps["engineer"].dataset_name_

        instance = cls(dataset_name=dataset_name)
        instance.pipeline_ = pipeline

        # Try to load report
        report_path = load_path.with_suffix(".json")
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                instance.report_ = json.load(f)

        logger.info(f"Pipeline and report loaded from {load_path}")
        return instance


def run_all_datasets(data_dir: str, output_dir: str) -> None:
    """Preprocesses all 4 smaller datasets, saves pipelines/reports, and prints a summary table."""
    logger.info("Initializing run_all_datasets preprocessing task...")
    
    loader = DatasetLoader()
    datasets = loader.load_all(data_dir)

    reports_combined = {}
    summary_rows = []

    for name, (X, y, features, meta) in datasets.items():
        logger.info(f"Processing dataset: {name}")

        pipeline = PreprocessingPipeline(dataset_name=name)
        pipeline.build()

        # Execute
        X_trans, y_trans = pipeline.fit_transform_and_report(X, y, name, output_dir)
        
        # Create pipelines/ subdirectory if it doesn't exist
        pipeline_dir = Path(output_dir) / "pipelines"
        pipeline_dir.mkdir(parents=True, exist_ok=True)
        
        # Save fitted pipeline
        pipeline_path = pipeline_dir / f"{name}_pipeline.joblib"
        pipeline.save(str(pipeline_path))
        logger.info(f"Fitted pipeline saved to {pipeline_path}")

        reports_combined[name] = pipeline.report_

        summary_rows.append({
            "Dataset": name,
            "Rows Before": X.shape[0],
            "Rows After": X_trans.shape[0],
            "Features Before": X.shape[1],
            "Features After": X_trans.shape[1]
        })

    # Save consolidated reports
    reports_dir = Path(output_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    combined_report_path = reports_dir / "preprocessing_report.json"
    with open(combined_report_path, "w", encoding="utf-8") as f:
        json.dump(reports_combined, f, indent=2)

    # Print summary table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 60)
    print("        CLINICALMIND DATA PREPROCESSING SUMMARY")
    print("=" * 60)
    print(df_summary.to_string(index=False))
    print("=" * 60 + "\n")

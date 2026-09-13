import os
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import TomekLinks

from src.utils.logger import get_logger
from src.data.loaders import DatasetLoader
from src.data.pipeline import PreprocessingPipeline

logger = get_logger()


class ClinicalSampler:
    """Handles class imbalance and stratified data splitting for clinical datasets.

    Supports SMOTE, BorderlineSMOTE, ADASYN, combined resampling (SMOTE + Tomek Links), and none.
    """

    def __init__(
        self,
        strategy: str = "smote",
        random_state: int = 42,
        sampling_ratio: float = 0.5
    ) -> None:
        """Initializes the ClinicalSampler.

        Args:
            strategy: Imbalance handling strategy ('smote', 'borderline_smote', 'adasyn', 'combined', 'none').
            random_state: Random state for reproducibility.
            sampling_ratio: Target minority class ratio after resampling.
        """
        valid_strategies = ["smote", "borderline_smote", "adasyn", "combined", "none"]
        strategy_lower = strategy.lower()
        if strategy_lower not in valid_strategies:
            raise ValueError(
                f"Invalid strategy '{strategy}'. Must be one of {valid_strategies}"
            )

        self.strategy = strategy_lower
        self.random_state = random_state
        self.sampling_ratio = sampling_ratio

    def fit_resample(
        self, X_train: pd.DataFrame, y_train: pd.Series, dataset_name: str = "dataset"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Applies the configured resampling strategy to the training dataset.

        Args:
            X_train: Training features DataFrame.
            y_train: Training labels Series.
            dataset_name: Name of the dataset for logging.

        Returns:
            Tuple[pd.DataFrame, pd.Series]: Resampled features and labels.
        """
        # Guard: check if binary classification
        n_classes = y_train.nunique()
        if n_classes != 2:
            logger.info(
                f"Target column is not binary (classes: {n_classes}). Skipping resampling for {dataset_name}."
            )
            return X_train, y_train

        class_counts = y_train.value_counts()
        majority_class = class_counts.idxmax()
        minority_class = class_counts.idxmin()
        n_majority = class_counts[majority_class]
        n_minority = class_counts[minority_class]

        current_ratio = float(n_minority / (n_majority + n_minority))

        # Guard: Strategy is none
        if self.strategy == "none":
            logger.info(f"Resampling strategy is 'none'. Skipping resampling for {dataset_name}.")
            return X_train, y_train

        # Guard: Current ratio meets or exceeds target ratio
        if current_ratio >= self.sampling_ratio:
            logger.info(
                f"Current minority ratio ({current_ratio:.2%}) is greater than or equal to the "
                f"target sampling ratio ({self.sampling_ratio:.2%}). Skipping resampling for {dataset_name}."
            )
            return X_train, y_train

        # Convert target sampling ratio (target minority size / total size)
        # to target ratio parameter (target minority size / majority size) for imblearn
        # N_minority_after / N_majority_after = r / (1 - r)
        target_strategy_ratio = self.sampling_ratio / (1.0 - self.sampling_ratio)
        if target_strategy_ratio > 1.0:
            target_strategy_ratio = 1.0

        # Guard: Too few minority samples to perform neighbor search
        if n_minority <= 1:
            logger.warning(
                f"Too few minority samples ({n_minority}) to construct neighbors. Skipping resampling."
            )
            return X_train, y_train

        # Dynamic neighbor safeguard: k_neighbors must be < n_minority
        k_neighbors = int(min(5, n_minority - 1))

        logger.info(f"Applying '{self.strategy}' resampling for {dataset_name}...")
        logger.info(
            f"  Before: {n_majority} majority, {n_minority} minority ({current_ratio:.2%})"
        )

        start_time = time.time()

        # Instantiate selected resampler
        if self.strategy == "smote":
            resampler = SMOTE(
                k_neighbors=k_neighbors,
                sampling_strategy=target_strategy_ratio,
                random_state=self.random_state
            )
        elif self.strategy == "borderline_smote":
            # Adjust m_neighbors for borderline identification
            m_neighbors = int(min(10, n_minority - 1))
            resampler = BorderlineSMOTE(
                k_neighbors=k_neighbors,
                m_neighbors=m_neighbors,
                sampling_strategy=target_strategy_ratio,
                random_state=self.random_state
            )
        elif self.strategy == "adasyn":
            resampler = ADASYN(
                n_neighbors=k_neighbors,
                sampling_strategy=target_strategy_ratio,
                random_state=self.random_state
            )
        elif self.strategy == "combined":
            # SMOTETomek cleans noisy boundaries by running SMOTE then removing Tomek links
            smote_inst = SMOTE(
                k_neighbors=k_neighbors,
                sampling_strategy=target_strategy_ratio,
                random_state=self.random_state
            )
            resampler = SMOTETomek(
                smote=smote_inst,
                tomek=TomekLinks(sampling_strategy="all"),
                random_state=self.random_state
            )
        else:
            logger.warning(f"Unrecognized strategy '{self.strategy}'. Skipping resampling.")
            return X_train, y_train

        X_resampled_arr, y_resampled_arr = resampler.fit_resample(X_train, y_train)
        elapsed_time = time.time() - start_time

        # Re-wrap in Pandas structures
        X_resampled = pd.DataFrame(X_resampled_arr, columns=X_train.columns)
        y_resampled = pd.Series(y_resampled_arr, name=y_train.name)

        class_counts_after = y_resampled.value_counts()
        n_majority_after = class_counts_after[majority_class]
        n_minority_after = class_counts_after[minority_class]
        ratio_after = float(n_minority_after / (n_majority_after + n_minority_after))

        logger.info(
            f"  After: {n_majority_after} majority, {n_minority_after} minority ({ratio_after:.2%}) "
            f"| Time: {elapsed_time:.3f}s"
        )

        return X_resampled, y_resampled

    def create_splits(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42,
        dataset_name: str = "dataset"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Splits the dataset into stratified train, validation, and test subsets, then resamples train.

        Args:
            X: Complete preprocessed features.
            y: Complete labels.
            test_size: Ratio of test partition.
            val_size: Ratio of validation partition.
            random_state: Random state for splitting reproducibility.
            dataset_name: Name of dataset for resampler logging.

        Returns:
            Tuple: X_train, X_val, X_test, y_train, y_val, y_test.
        """
        logger.info(f"Splitting dataset {dataset_name} (stratify={y.nunique() > 1})...")

        # Step 1: Split into train_val and test sets
        stratify_y = y if y.nunique() > 1 else None
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_y
        )

        # Step 2: Split train_val into train and validation sets
        # Adjust val_size to represent fraction of original dataset
        val_size_relative = val_size / (1.0 - test_size)
        stratify_train_val = y_train_val if y_train_val.nunique() > 1 else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_size_relative,
            random_state=random_state,
            stratify=stratify_train_val
        )

        # Step 3: Assert class distribution proportions are preserved in val and test
        original_dist = y.value_counts(normalize=True).to_dict()
        val_dist = y_val.value_counts(normalize=True).to_dict()
        test_dist = y_test.value_counts(normalize=True).to_dict()

        for label, original_prop in original_dist.items():
            val_prop = val_dist.get(label, 0.0)
            test_prop = test_dist.get(label, 0.0)

            # Assert within 5% absolute tolerance
            assert np.isclose(val_prop, original_prop, atol=0.05), (
                f"Class distribution not preserved in Validation set. "
                f"Label: {label} | Val ratio: {val_prop:.3f} | Original: {original_prop:.3f}"
            )
            assert np.isclose(test_prop, original_prop, atol=0.05), (
                f"Class distribution not preserved in Test set. "
                f"Label: {label} | Test ratio: {test_prop:.3f} | Original: {original_prop:.3f}"
            )

        logger.info(
            f"Splits generated successfully. Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, "
            f"Test: {X_test.shape[0]}"
        )

        # Step 4: Apply resampling ONLY to the training set
        X_train_resampled, y_train_resampled = self.fit_resample(X_train, y_train, dataset_name)

        return X_train_resampled, X_val, X_test, y_train_resampled, y_val, y_test

    def save_splits(
        self,
        splits: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series],
        dataset_name: str,
        output_dir: str
    ) -> None:
        """Serializes split arrays as .npy files and writes standard metadata JSON.

        Args:
            splits: Tuple of X_train, X_val, X_test, y_train, y_val, y_test.
            dataset_name: Unique name of the dataset.
            output_dir: Destination path to write outputs.
        """
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Serialize files to NumPy binary formats
        np.save(out_path / f"{dataset_name}_X_train.npy", X_train.to_numpy() if hasattr(X_train, "to_numpy") else X_train)
        np.save(out_path / f"{dataset_name}_X_val.npy", X_val.to_numpy() if hasattr(X_val, "to_numpy") else X_val)
        np.save(out_path / f"{dataset_name}_X_test.npy", X_test.to_numpy() if hasattr(X_test, "to_numpy") else X_test)
        np.save(out_path / f"{dataset_name}_y_train.npy", y_train.to_numpy() if hasattr(y_train, "to_numpy") else y_train)
        np.save(out_path / f"{dataset_name}_y_val.npy", y_val.to_numpy() if hasattr(y_val, "to_numpy") else y_val)
        np.save(out_path / f"{dataset_name}_y_test.npy", y_test.to_numpy() if hasattr(y_test, "to_numpy") else y_test)

        # Helper to convert class distribution dict keys to strings and values to serializable types
        def format_dist(y_series) -> Dict[str, int]:
            counts = pd.Series(y_series).value_counts().to_dict()
            return {str(k): int(v) for k, v in counts.items()}

        # 2. Extract final resampling ratio if binary classification
        resampling_ratio = None
        if pd.Series(y_train).nunique() == 2:
            counts = pd.Series(y_train).value_counts()
            resampling_ratio = float(counts.min() / counts.sum())

        # 3. Save splits metadata JSON
        metadata = {
            "dataset_name": dataset_name,
            "resampling_strategy_used": self.strategy,
            "target_sampling_ratio": self.sampling_ratio,
            "resampling_ratio_achieved": resampling_ratio,
            "splits": {
                "train": {
                    "n_samples": int(X_train.shape[0]),
                    "class_distribution": format_dist(y_train)
                },
                "val": {
                    "n_samples": int(X_val.shape[0]),
                    "class_distribution": format_dist(y_val)
                },
                "test": {
                    "n_samples": int(X_test.shape[0]),
                    "class_distribution": format_dist(y_test)
                }
            },
            "features": list(X_train.columns) if hasattr(X_train, "columns") else []
        }

        metadata_path = out_path / f"{dataset_name}_splits_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved splits arrays and metadata for {dataset_name} in: {out_path}")

    def compare_strategies(self, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
        """Benchmarks all three resampling strategies along with None and BorderlineSMOTE.

        Args:
            X_train: Training features.
            y_train: Training labels.

        Returns:
            pd.DataFrame: Comparison statistics table.
        """
        strategies = ["smote", "borderline_smote", "adasyn", "combined", "none"]
        results = []

        for strat in strategies:
            sampler = ClinicalSampler(
                strategy=strat,
                random_state=self.random_state,
                sampling_ratio=self.sampling_ratio
            )

            start_time = time.time()
            try:
                X_res, y_res = sampler.fit_resample(X_train, y_train, dataset_name="comparison")
                elapsed = time.time() - start_time

                counts = pd.Series(y_res).value_counts()
                if len(counts) == 2:
                    min_ratio = float(counts.min() / counts.sum())
                else:
                    min_ratio = 1.0 / len(counts) if len(counts) > 0 else 0.0

                results.append({
                    "strategy": strat,
                    "n_samples_after": int(X_res.shape[0]),
                    "minority_ratio_after": min_ratio,
                    "time_elapsed_seconds": elapsed
                })
            except Exception as e:
                logger.warning(f"Strategy '{strat}' failed during benchmark: {e}")
                results.append({
                    "strategy": strat,
                    "n_samples_after": None,
                    "minority_ratio_after": None,
                    "time_elapsed_seconds": None
                })

        return pd.DataFrame(results)

    def plot_resampling(
        self,
        y_before: pd.Series,
        y_after: pd.Series,
        dataset_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """Generates side-by-side bar charts displaying class distributions before vs after.

        Args:
            y_before: Training labels before resampling.
            y_after: Training labels after resampling.
            dataset_name: Dataset identifier.
            save_path: Optional path to export file.
        """
        s_before = pd.Series(y_before)
        s_after = pd.Series(y_after)

        counts_before = s_before.value_counts().sort_index()
        counts_after = s_after.value_counts().sort_index()

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

        # Sleek color scheme (steel blue and soft coral)
        colors = ["#4682B4", "#F08080"]

        # Before Resampling
        sns.barplot(
            x=[str(x) for x in counts_before.index],
            y=counts_before.values,
            ax=axes[0],
            palette=colors[:len(counts_before)],
            hue=[str(x) for x in counts_before.index],
            legend=False
        )
        axes[0].set_title(f"Class Distribution Before Resampling\n({dataset_name})", fontsize=12, pad=10)
        axes[0].set_ylabel("Sample Count", fontsize=10)
        axes[0].set_xlabel("Class Label", fontsize=10)
        for container in axes[0].containers:
            axes[0].bar_label(container, fmt="%d", label_type="edge", padding=3)

        # After Resampling
        sns.barplot(
            x=[str(x) for x in counts_after.index],
            y=counts_after.values,
            ax=axes[1],
            palette=colors[:len(counts_after)],
            hue=[str(x) for x in counts_after.index],
            legend=False
        )
        axes[1].set_title(f"Class Distribution After Resampling\n({self.strategy.upper()})", fontsize=12, pad=10)
        axes[1].set_xlabel("Class Label", fontsize=10)
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%d", label_type="edge", padding=3)

        plt.tight_layout()

        if save_path:
            save_path_p = Path(save_path)
            save_path_p.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path_p, dpi=150, bbox_inches="tight")
            logger.info(f"Resampling comparison plot saved to {save_path_p}")
            plt.close()
        else:
            plt.show()


def run_all_splits(data_dir: str, output_dir: str, strategy: str = "smote") -> None:
    """Convenience task script that loads, pre-processes, splits, and resamples all 4 smaller datasets.

    Args:
        data_dir: Directory containing raw datasets.
        output_dir: Destination path to write outputs.
        strategy: Selected imbalance handling strategy.
    """
    logger.info("Initializing run_all_splits preprocessing, splitting, and resampling pipeline...")

    loader = DatasetLoader()
    datasets = loader.load_all(data_dir)

    sampler = ClinicalSampler(strategy=strategy, random_state=42, sampling_ratio=0.5)
    summary_rows = []

    for name, (X, y, features, meta) in datasets.items():
        logger.info(f"Processing dataset splits: {name}")

        # 1. Run Preprocessing Pipeline
        pipeline = PreprocessingPipeline(dataset_name=name)
        pipeline.build()
        X_trans, y_trans = pipeline.fit_transform_and_report(X, y, name, output_dir)

        # Save fitted pipeline
        pipeline_dir = Path(output_dir) / "pipelines"
        pipeline_dir.mkdir(parents=True, exist_ok=True)
        pipeline_path = pipeline_dir / f"{name}_pipeline.joblib"
        pipeline.save(str(pipeline_path))
        logger.info(f"Fitted pipeline saved to {pipeline_path}")

        # Keep original y_train for distribution comparison plotting
        # Stratified splits with test and validation
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X_trans, y_trans, test_size=0.15, random_state=42, stratify=y_trans if y_trans.nunique() > 1 else None
        )
        val_size_relative = 0.15 / 0.85
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_size_relative, random_state=42, stratify=y_train_val if y_train_val.nunique() > 1 else None
        )

        y_train_before = y_train.copy()

        # 2. Resample the training partition
        X_train_res, y_train_res = sampler.fit_resample(X_train, y_train, dataset_name=name)

        # 3. Save the resampled splits
        splits_dir = Path(output_dir) / "splits"
        sampler.save_splits(
            (X_train_res, X_val, X_test, y_train_res, y_val, y_test),
            dataset_name=name,
            output_dir=str(splits_dir)
        )

        # 4. Generate comparison plots
        if y_trans.nunique() == 2:
            plot_dir = Path(output_dir) / "plots"
            plot_path = plot_dir / f"{name}_resampling_comparison.png"
            sampler.plot_resampling(y_train_before, y_train_res, name, save_path=str(plot_path))

        # 5. Extract minority ratio
        if y_train_res.nunique() == 2:
            counts = y_train_res.value_counts()
            minority_prop = f"{float(counts.min() / counts.sum()):.2%}"
        else:
            minority_prop = "N/A"

        summary_rows.append({
            "Dataset": name,
            "Train Size (Resampled)": X_train_res.shape[0],
            "Val Size": X_val.shape[0],
            "Test Size": X_test.shape[0],
            "Minority Ratio (Train)": minority_prop
        })

    # Print summary table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 80)
    print("                  CLINICALMIND DATA SPLITS SUMMARY")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ClinicalMind split generation pipeline.")
    parser.add_argument(
        "--run_all",
        action="store_true",
        help="If set, runs preprocessing and splits generation for all datasets."
    )
    parser.add_argument(
        "--data_dir",
        default="data",
        help="Directory containing raw datasets."
    )
    parser.add_argument(
        "--output_dir",
        default="data/processed",
        help="Target folder to export preprocessed splits and pipelines."
    )
    args = parser.parse_args()
    
    if args.run_all:
        raw_data_dir = os.path.join(args.data_dir, "raw")
        if not os.path.exists(raw_data_dir) and os.path.exists(args.data_dir):
            raw_data_dir = args.data_dir
        run_all_splits(raw_data_dir, args.output_dir)

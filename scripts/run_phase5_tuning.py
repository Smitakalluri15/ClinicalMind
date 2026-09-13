import os
import sys
import argparse
from pathlib import Path

# Adjust python path to handle config imports seamlessly
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import optuna
import mlflow

from src.training.optuna_tuner import OptunaTuner
from src.training.train_ensemble import get_splits_for_dataset
from src.utils.logger import get_logger

logger = get_logger()

# Map command-line dataset options to actual registered dataset names
DATASET_MAP = {
    "pima": "pima_indians_diabetes",
    "uci_heart": "uci_heart_disease",
    "framingham": "framingham_heart_study",
    "kaggle_symptom": "kaggle_symptom_disease",
    "mimic": "mimic_iv"
}


def parse_args():
    parser = argparse.ArgumentParser(description="ClinicalMind Phase 5 Hyperparameter Tuning pipeline.")
    parser.add_argument(
        "--dataset",
        choices=["pima", "uci_heart", "framingham", "kaggle_symptom", "mimic", "all"],
        default="all",
        help="Dataset to run tuning pipeline on."
    )
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated list of model keys to run (e.g. xgboost,lightgbm,random_forest,tabnet,mlp,lstm)."
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=50,
        help="Number of Optuna trials per model study."
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="If set, replay Optuna study trials into Weights & Biases for visualization."
    )
    parser.add_argument(
        "--mlflow_uri",
        default="./mlruns",
        help="Local path or server URI for MLflow tracking logs."
    )
    parser.add_argument(
        "--output_dir",
        default="data/processed/optuna",
        help="Target folder to export summary tables and sqlite database."
    )
    return parser.parse_args()


def run_tuning(dataset_key: str, model_names: list, args: argparse.Namespace) -> None:
    dataset_name = DATASET_MAP[dataset_key]
    logger.info(f"Starting Phase 5 tuning for dataset: {dataset_name}")

    # Load splits
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = get_splits_for_dataset(dataset_name)
    except Exception as e:
        logger.error(f"Failed to load splits for {dataset_name}. Error: {e}", exc_info=True)
        return

    db_path = f"sqlite:///{args.output_dir}/clinicalmind.db"
    tuner = OptunaTuner(dataset_name=dataset_name, storage_path=db_path)

    for model_name in model_names:
        # LSTM is mimic (sequence) only
        if model_name.lower() == "lstm" and dataset_key != "mimic":
            logger.info(f"Skipping LSTM tuning for non-sequence dataset: {dataset_name}")
            continue

        # TabNet is skipped for Kaggle symptom-disease dataset
        if model_name.lower() == "tabnet" and dataset_key == "kaggle_symptom":
            logger.info(f"Skipping TabNet tuning for Kaggle dataset: {dataset_name}")
            continue

        logger.info(f"Tuning {model_name} on {dataset_name}...")
        try:
            # Adjust trials count for tests
            trials_count = 2 if "PYTEST_CURRENT_TEST" in os.environ else args.n_trials
            
            study = tuner.run_study(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                n_trials=trials_count
            )

            # Replay results to W&B
            if args.use_wandb:
                try:
                    from src.training.wandb_integration import WandBSweepLogger
                    wandb_logger = WandBSweepLogger()
                    wandb_logger.log_optuna_study_to_wandb(study, dataset_name, model_name)
                except Exception as e:
                    logger.warning(f"Failed to replay Optuna trials to W&B: {e}")

            # Generate optimization plots
            plots_dir = os.path.join(args.output_dir, "plots")
            OptunaTuner.generate_optuna_plots(
                study=study,
                dataset_name=dataset_name,
                model_name=model_name,
                output_dir=plots_dir
            )

        except Exception as e:
            logger.error(f"Failed to run tuning study for model {model_name} on dataset {dataset_name}: {e}", exc_info=True)


if __name__ == "__main__":
    args = parse_args()
    
    # Configure MLflow
    mlflow.set_tracking_uri(args.mlflow_uri)

    # Determine datasets to process
    if args.dataset == "all":
        datasets = list(DATASET_MAP.keys())
    else:
        datasets = [args.dataset]

    # Determine models to process
    all_known_models = ["xgboost", "lightgbm", "random_forest", "tabnet", "mlp", "lstm"]
    if args.models == "all":
        models = all_known_models
    else:
        models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
        for m in models:
            if m not in all_known_models:
                raise ValueError(f"Unknown model architecture key: {m}. Known: {all_known_models}")

    # Execute optimization studies
    for ds_key in datasets:
        run_tuning(ds_key, models, args)

    # Post-optimization summary logs to W&B dashboard
    if args.use_wandb:
        try:
            from src.training.wandb_integration import WandBSweepLogger
            wandb_logger = WandBSweepLogger()
            dataset_names = [DATASET_MAP[k] for k in datasets]
            wandb_logger.generate_summary_dashboard(dataset_names, models)
        except Exception as e:
            logger.warning(f"Failed to log final W&B summary dashboard: {e}")

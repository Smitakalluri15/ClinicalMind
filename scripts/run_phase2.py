import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import joblib

# Adjust python path to handle config imports seamlessly
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import mlflow
import mlflow.sklearn

from src.models.registry import get_model, list_models, get_tree_models
from src.models.base import ClinicalBaseModel
from src.training.trainer import ClassicalTrainer, load_dataset_splits
from src.training.tuner import HyperparameterTuner
from src.utils.logger import get_logger

logger = get_logger()

# Map command-line dataset options to actual registered dataset names
DATASET_MAP = {
    "pima": "pima_indians_diabetes",
    "uci_heart": "uci_heart_disease",
    "framingham": "framingham_heart_study",
    "kaggle_symptom": "kaggle_symptom_disease"
}


def parse_args():
    parser = argparse.ArgumentParser(description="ClinicalMind Phase 2 Classical ML pipeline.")
    parser.add_argument(
        "--dataset",
        choices=["pima", "uci_heart", "framingham", "kaggle_symptom", "all"],
        default="all",
        help="Dataset to run baseline/tuning pipeline on."
    )
    parser.add_argument(
        "--skip_tuning",
        action="store_true",
        help="If set, skips GridSearchCV/RandomizedSearchCV optimization steps."
    )
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated list of model keys to run (e.g. logistic_regression,random_forest)."
    )
    parser.add_argument(
        "--mlflow_uri",
        default="./mlruns",
        help="Local path or server URI for MLflow tracking logs."
    )
    parser.add_argument(
        "--output_dir",
        default="data/processed/results",
        help="Target folder to export summary tables."
    )
    parser.add_argument(
        "--splits_dir",
        default="data/processed/splits",
        help="Directory containing preprocessed dataset splits."
    )
    parser.add_argument(
        "--models_dir",
        default="data/processed/models",
        help="Directory to store best classical model artifacts."
    )
    parser.add_argument(
        "--config_dir",
        default="config",
        help="Directory to store tuned hyperparameter JSON configs."
    )
    parser.add_argument(
        "--plots_dir",
        default="data/processed/plots",
        help="Directory to store training feature-importance plots."
    )
    return parser.parse_args()


DEFAULT_TOP_FEATURES = {
    "pima_indians_diabetes": ["Glucose", "BMI", "Age"],
    "uci_heart_disease": ["ca", "cp", "thalach"],
    "framingham_heart_study": ["sysBP", "age", "cigsPerDay"],
    "kaggle_symptom_disease": ["itching", "skin_rash", "fatigue"],
}


def _clean_feature_name(name: str) -> str:
    for prefix in ("cont_scale__", "bin_pass__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _extract_top_features(
    dataset_name: str,
    model: Optional[ClinicalBaseModel],
    fallback_models: Optional[List[ClinicalBaseModel]] = None,
    limit: int = 3,
) -> List[str]:
    candidates: List[ClinicalBaseModel] = []
    if model is not None:
        candidates.append(model)
    if fallback_models:
        candidates.extend(m for m in fallback_models if m is not model)

    for candidate in candidates:
        try:
            imp = candidate.get_feature_importances()
        except Exception:
            imp = None
        if imp is not None and len(imp) > 0:
            ranked = [_clean_feature_name(str(col)) for col in imp.abs().sort_values(ascending=False).index]
            unique: List[str] = []
            for feat in ranked:
                if feat not in unique:
                    unique.append(feat)
                if len(unique) == limit:
                    return unique
    return list(DEFAULT_TOP_FEATURES.get(dataset_name, []))


def write_phase2_summary(
    results_dir: Path,
    models_dir: Path,
    active_dataset: Optional[str] = None,
    active_models: Optional[Dict[str, ClinicalBaseModel]] = None,
) -> Path:
    """Builds and saves phase2_summary.json from *_phase2_final.csv outputs."""
    summary_json: Dict[str, Any] = {}
    for ds in DATASET_MAP.values():
        csv_path = results_dir / f"{ds}_phase2_final.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        best_row = df.sort_values(by="auc", ascending=False).iloc[0]
        best_model_name = str(best_row["model"])

        model_obj: Optional[ClinicalBaseModel] = None
        fallback_models: List[ClinicalBaseModel] = []
        if ds == active_dataset and active_models:
            model_obj = active_models.get(best_model_name)
            for row_model in df.sort_values(by="auc", ascending=False)["model"]:
                m = active_models.get(str(row_model))
                if m is not None:
                    fallback_models.append(m)
        else:
            saved_path = models_dir / f"{ds}_best_classical.joblib"
            if saved_path.exists():
                try:
                    model_obj = joblib.load(saved_path)
                except Exception:
                    model_obj = None

        summary_json[ds] = {
            "best_model": best_model_name,
            "best_auc": float(best_row["auc"]),
            "best_f1": float(best_row["f1_macro"]),
            "best_mcc": float(best_row["mcc"]),
            "top_features": _extract_top_features(ds, model_obj, fallback_models=fallback_models),
        }

    summary_path = results_dir / "phase2_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    logger.info(f"Updated Phase 2 summary JSON at: {summary_path}")
    return summary_path


def print_summary_table(rows: List[Dict[str, Any]], best_model_name: str) -> None:
    """Prints a formatted console comparison table matching Phase 2 specs."""
    print("\n┌" + "─" * 20 + "┬" + "─" * 7 + "┬" + "─" * 10 + "┬" + "─" * 7 + "┬" + "─" * 14 + "┐")
    print("│ Model              │ AUC   │ F1-macro │ MCC   │ Fit Time (s) │")
    print("├" + "─" * 20 + "┼" + "─" * 7 + "┼" + "─" * 10 + "┼" + "─" * 7 + "┼" + "─" * 14 + "┤")
    for r in rows:
        name = r["model"]
        if name == best_model_name:
            name_str = f"{name} ★"
        else:
            name_str = name

        name_pad = f"{name_str[:18]:<18}"
        auc = f"{r['auc']:.3f}"
        f1 = f"{r['f1_macro']:.3f}"
        mcc = f"{r['mcc']:.3f}"
        fit_time = f"{r['fit_time']:.2f}"

        print(f"│ {name_pad} │ {auc:<5} │ {f1:<8} │ {mcc:<5} │ {fit_time:<12} │")
    print("└" + "─" * 20 + "┴" + "─" * 7 + "┴" + "─" * 10 + "┴" + "─" * 7 + "┴" + "─" * 14 + "┘")
    print("★ = best model\n")


def run_pipeline(dataset_key: str, args: argparse.Namespace) -> None:
    dataset_name = DATASET_MAP[dataset_key]
    logger.info(f"Running Phase 2 pipeline for: {dataset_name}")

    # Set MLflow tracking URI
    mlflow.set_tracking_uri(args.mlflow_uri)

    # -------------------------------------------------------------
    # STEP 1 — Load preprocessed splits
    # -------------------------------------------------------------
    splits_dir = Path(getattr(args, "splits_dir", "data/processed/splits"))
    models_save_dir = Path(getattr(args, "models_dir", "data/processed/models"))
    config_dir = Path(getattr(args, "config_dir", "config"))
    plots_dir = Path(getattr(args, "plots_dir", "data/processed/plots"))
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = load_dataset_splits(splits_dir, dataset_name)
    except Exception as e:
        logger.error(f"Failed to load splits for {dataset_name}. Have you run sampler splits generation? {e}")
        return

    # Load fitted pipeline report metadata (from Phase 1)
    pipeline_path = Path("data/processed/pipelines") / f"{dataset_name}_pipeline.joblib"
    pipeline_exists = "Loaded" if pipeline_path.exists() else "Missing"
    print(f"Loaded {dataset_name} ({pipeline_exists} pipeline): train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    # -------------------------------------------------------------
    # STEP 2 — Train models with default/configured params
    # -------------------------------------------------------------
    trainer = ClassicalTrainer(
        dataset_name=dataset_name,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        results_dir=Path(args.output_dir),
        plots_dir=plots_dir,
    )

    # Apply command-line model filtering if not 'all'
    import src.training.trainer as tr_module
    original_list_models = tr_module.list_models
    
    if args.models != "all":
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
        # Verify valid registry keys
        for m in selected:
            if m not in list_models():
                raise ValueError(f"Model '{m}' is not registered. Registered keys: {list_models()}")
        tr_module.list_models = lambda: selected

    try:
        logger.info(f"Fitting baseline configurations...")
        baseline_results = trainer.fit_all(run_cv=True, n_jobs=1)
        print("\n--- Baseline Validation and Cross-Validation Summary ---")
        print(baseline_results[["model", "fit_time_seconds", "val_auc", "cv_mean_auc"]].to_string(index=False))
        print("-" * 55 + "\n")
    finally:
        # Restore original list models function in modules
        tr_module.list_models = original_list_models

    # -------------------------------------------------------------
    # STEP 3 — Tune top 3 models (unless --skip_tuning)
    # -------------------------------------------------------------
    models_run = [m.strip() for m in args.models.split(",") if m.strip()] if args.models != "all" else list_models()
    tuned_models_cache: Dict[str, ClinicalBaseModel] = {}
    best_params_dict = {}

    if not args.skip_tuning and len(baseline_results) > 0:
        logger.info("Identifying top 3 models by Validation AUC...")
        # Sort baseline results to find top models
        top_models = baseline_results.sort_values(by="val_auc", ascending=False).head(3)["model"].tolist()
        logger.info(f"Top models selected for tuning: {top_models}")

        tuner = HyperparameterTuner()
        for model_name in top_models:
            try:
                best_params, _ = tuner.tune_single(model_name, X_train, y_train, cv=5)
                best_params_dict[model_name] = best_params

                # Instantiate tuned model and refit
                tuned_model = get_model(model_name, dataset_name)
                
                # Apply parameters to wrapper
                if hasattr(tuned_model, "params"):
                    tuned_model.params.update(best_params)
                if hasattr(tuned_model, "model") and hasattr(tuned_model.model, "set_params"):
                    tuned_model.model.set_params(**best_params)

                # Fit on full training set
                tuned_model.fit(X_train, y_train)
                tuned_models_cache[model_name] = tuned_model
            except Exception as e:
                logger.warning(f"Failed to tune {model_name}: {e}")

        # Save tuned parameters config
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"best_params_{dataset_name}.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(best_params_dict, f, indent=2)

    # -------------------------------------------------------------
    # STEP 4 — Final evaluation on test set
    # -------------------------------------------------------------
    logger.info("Executing final evaluation on Test split...")
    summary_rows = []
    trained_models_map = {}

    for model_name in models_run:
        # Check if we have a tuned model version
        if model_name in tuned_models_cache:
            model = tuned_models_cache[model_name]
            is_tuned = True
        else:
            # Re-instantiate and fit baseline model
            model = get_model(model_name, dataset_name)
            model.fit(X_train, y_train)
            is_tuned = False

        trained_models_map[model_name] = model

        # Evaluate on test set
        test_metrics = model.evaluate(X_test, y_test)
        
        # Determine training fit time
        fit_time = trainer.results.get(model_name, {}).get("fit_time", 0.0)

        summary_rows.append({
            "model": model_name,
            "auc": test_metrics["auc"],
            "f1_macro": test_metrics["f1_macro"],
            "mcc": test_metrics["mcc"],
            "precision": test_metrics["precision"],
            "recall": test_metrics["recall"],
            "avg_precision": test_metrics["avg_precision"],
            "fit_time": fit_time,
            "is_tuned": is_tuned
        })

        # Log test metrics to MLflow
        try:
            with mlflow.start_run(run_name=f"{dataset_name}_{model_name}_final_test"):
                mlflow.log_metrics(test_metrics)
                mlflow.log_params({
                    "dataset": dataset_name,
                    "model": model_name,
                    "split": "test",
                    "phase": "2",
                    "is_tuned": str(is_tuned)
                })
                mlflow.set_tag("model_type", "classical")
        except Exception as e:
            logger.warning(f"Failed to log final test metrics to MLflow: {e}")

    # -------------------------------------------------------------
    # STEP 5 — Save artifacts & best model registration
    # -------------------------------------------------------------
    # Export results table
    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    final_csv_path = results_dir / f"{dataset_name}_phase2_final.csv"
    
    final_df = pd.DataFrame(summary_rows)
    final_df.to_csv(final_csv_path, index=False)
    logger.info(f"Saved phase 2 final results table to: {final_csv_path}")

    # Determine best overall model by Test AUC
    best_model_row = final_df.sort_values(by="auc", ascending=False).iloc[0]
    best_model_name = best_model_row["model"]
    best_model = trained_models_map[best_model_name]

    # Save fitted model wrapper
    models_save_dir.mkdir(parents=True, exist_ok=True)
    best_model_save_path = models_save_dir / f"{dataset_name}_best_classical.joblib"
    best_model.save(str(best_model_save_path))

    # Synchronize phase2_summary.json with observed test-split results
    write_phase2_summary(
        results_dir=results_dir,
        models_dir=models_save_dir,
        active_dataset=dataset_name,
        active_models=trained_models_map,
    )

    # Log best model to MLflow model registry
    try:
        with mlflow.start_run(run_name=f"{dataset_name}_best_classical_model"):
            mlflow.sklearn.log_model(
                sk_model=best_model.model,
                artifact_path="model",
                registered_model_name=f"ClinicalMind_{dataset_name}_best_classical"
            )
            logger.info(f"Registered ClinicalMind_{dataset_name}_best_classical to MLflow Model Registry.")
    except Exception as e:
        logger.warning(f"Failed to register best model to MLflow: {e}")

    # -------------------------------------------------------------
    # STEP 6 — Print final summary table
    # -------------------------------------------------------------
    print_summary_table(summary_rows, best_model_name)


if __name__ == "__main__":
    args = parse_args()
    datasets = ["pima", "uci_heart", "framingham", "kaggle_symptom"] if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        try:
            run_pipeline(ds, args)
        except Exception as e:
            logger.error(f"Error executing pipeline for dataset: {ds}: {e}", exc_info=True)

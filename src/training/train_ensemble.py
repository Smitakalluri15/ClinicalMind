import os
import time
import warnings
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, precision_score, recall_score, average_precision_score

import mlflow
from src.models.stacking_ensemble import ClinicalStackingEnsemble
from src.training.oof_generator import OOFGenerator
from src.utils.logger import get_logger

logger = get_logger()


def get_splits_for_dataset(
    dataset_name: str,
    data_dir: str = "data/processed"
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Retrieves train, validation, and test splits for the specified dataset."""
    if dataset_name == "mimic_iv":
        # Load MIMIC splits dynamically
        from src.data.mimic_loader import MIMICLoader
        from src.models.lstm_model import ClinicalLSTM
        
        loader = MIMICLoader()
        mimic_dir = "data/raw/mimic-iv"
        mimic_path = Path(mimic_dir)
        
        # Build mock mimic data if raw tables do not exist
        if not mimic_path.exists() or not list(mimic_path.glob("*.csv")):
            from src.training.train_lstm import create_mock_mimic_data
            create_mock_mimic_data(mimic_path, n_patients=200)
            
        cohort = loader.load_cohort(mimic_dir, max_patients=5000, dry_run=False)
        subject_ids = list(cohort["subject_id"].unique())
        stay_ids = list(cohort["stay_id"].unique())
        n_patients = len(stay_ids)
        
        # Pivot hourly vital signs (6 vitals)
        vital_itemids = [220045, 220179, 220180, 220277, 223761, 220739]
        chartevents_path = loader._locate_file(mimic_dir, "chartevents.csv")
        
        vitals = loader.load_vitals_chunked(
            chartevents_path=chartevents_path,
            subject_ids=subject_ids,
            itemids=vital_itemids,
            chunksize=100000,
            dry_run=False
        )
        
        full_index = pd.MultiIndex.from_product(
            [stay_ids, range(48)], 
            names=["stay_id", "hour_bin"]
        )
        vitals_reindexed = vitals.reindex(full_index)
        vitals_filled = vitals_reindexed.groupby("stay_id", group_keys=False).ffill().bfill().fillna(0.0)
        
        # Verify columns exist
        for itemid in vital_itemids:
            if itemid not in vitals_filled.columns:
                vitals_filled[itemid] = 0.0
        vitals_ordered = vitals_filled[vital_itemids]
        
        # Shape: (N, 48, 6)
        X_seq = vitals_ordered.values.reshape(n_patients, 48, len(vital_itemids))
        
        # Align targets
        cohort_aligned = cohort.set_index("stay_id").reindex(stay_ids).reset_index()
        y = cohort_aligned["hospital_expire_flag"].values.astype(int)
        
        from sklearn.model_selection import train_test_split
        if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 2:
            train_idx, test_val_idx, y_train, y_test_val = train_test_split(
                np.arange(n_patients), y, test_size=0.30, random_state=42, stratify=y
            )
            val_idx, test_idx, y_val, y_test = train_test_split(
                test_val_idx, y_test_val, test_size=0.50, random_state=42, stratify=y_test_val
            )
        else:
            train_idx, test_val_idx, y_train, y_test_val = train_test_split(
                np.arange(n_patients), y, test_size=0.30, random_state=42
            )
            val_idx, test_idx, y_val, y_test = train_test_split(
                test_val_idx, y_test_val, test_size=0.50, random_state=42
            )
            
        return X_seq[train_idx], X_seq[val_idx], X_seq[test_idx], y_train, y_val, y_test
    else:
        from src.training.trainer import load_dataset_splits
        splits_dir = Path(data_dir) / "splits"
        X_train, X_val, X_test, y_train, y_val, y_test = load_dataset_splits(splits_dir, dataset_name)
        return X_train, X_val, X_test, y_train, y_val, y_test


def train_stacking_ensemble(
    dataset_name: str,
    oof_data: dict,
    mlflow_experiment: str = "ClinicalMind/Ensemble"
) -> ClinicalStackingEnsemble:
    """Trains the ClinicalStackingEnsemble meta-learner on out-of-fold training predictions.

    Args:
        dataset_name: Unique dataset identifier.
        oof_data: Dict containing level-0 oof_train, test_preds, oof_auc_per_model, and fitted_models.
        mlflow_experiment: Target MLflow experiment namespace.

    Returns:
        ClinicalStackingEnsemble: The fitted ensemble instance.
    """
    logger.info(f"Starting stacking ensemble workflow for dataset: {dataset_name}")
    
    oof_train = oof_data["oof_train"]
    test_preds = oof_data["test_preds"]
    
    # Reload original split data to retrieve target labels
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits_for_dataset(dataset_name)
    
    # Align labels with combined training dataset splits
    if dataset_name == "mimic_iv":
        y_train_val = np.concatenate([y_train, y_val])
        y_test_arr = np.asarray(y_test)
    else:
        y_train_val = pd.concat([y_train, y_val], axis=0).reset_index(drop=True).values
        y_test_arr = np.asarray(y_test)
        
    level0_model_names = list(oof_train.columns)
    n_classes = len(np.unique(y_train_val))
    
    # 1. Nested Cross-Validation to select between logistic and lightgbm meta-learners
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    meta_learner_candidates = ["logistic", "lightgbm"]
    best_candidate = None
    best_candidate_score = -1.0
    
    for candidate in meta_learner_candidates:
        cv_scores = []
        for train_idx, val_idx in skf.split(oof_train, y_train_val):
            oof_tr_fold = oof_train.iloc[train_idx]
            y_tr_fold = y_train_val[train_idx]
            oof_va_fold = oof_train.iloc[val_idx]
            y_va_fold = y_train_val[val_idx]
            
            ensemble_fold = ClinicalStackingEnsemble(
                dataset_name=dataset_name,
                meta_learner=candidate,
                level0_model_names=level0_model_names
            )
            ensemble_fold.fit(oof_tr_fold, y_tr_fold)
            val_probs = ensemble_fold.predict_proba(oof_va_fold)
            
            if n_classes > 2:
                try:
                    auc = roc_auc_score(y_va_fold, val_probs, multi_class="ovr", average="macro")
                except Exception:
                    auc = 0.5
            else:
                try:
                    auc = roc_auc_score(y_va_fold, val_probs[:, 1] if val_probs.ndim == 2 and val_probs.shape[1] > 1 else val_probs)
                except Exception:
                    auc = 0.5
            cv_scores.append(auc)
            
        mean_cv_score = float(np.mean(cv_scores))
        logger.info(f"Meta-learner: {candidate} | Mean OOF CV AUC: {mean_cv_score:.4f}")
        
        if mean_cv_score > best_candidate_score:
            best_candidate_score = mean_cv_score
            best_candidate = candidate
            
    logger.info(f"Selected meta-learner: {best_candidate} with Mean CV AUC: {best_candidate_score:.4f}")
    
    # 2. Fit final ensemble on full training data
    ensemble = ClinicalStackingEnsemble(
        dataset_name=dataset_name,
        meta_learner=best_candidate,
        level0_model_names=level0_model_names
    )
    ensemble.fit(oof_train, y_train_val, standalone_auc_dict=oof_data["oof_auc_per_model"])
    
    # 3. Evaluate on test predictions
    final_test_probs = ensemble.predict_proba(test_preds)
    final_test_preds = ensemble.predict(test_preds)
    
    test_metrics = {}
    if n_classes > 2:
        try:
            test_metrics["auc"] = float(roc_auc_score(y_test_arr, final_test_probs, multi_class="ovr", average="macro"))
        except Exception:
            test_metrics["auc"] = 0.5
        test_metrics["f1_macro"] = float(f1_score(y_test_arr, final_test_preds, average="macro"))
        test_metrics["mcc"] = float(matthews_corrcoef(y_test_arr, final_test_preds))
        test_metrics["precision"] = float(precision_score(y_test_arr, final_test_preds, average="macro", zero_division=0))
        test_metrics["recall"] = float(recall_score(y_test_arr, final_test_preds, average="macro", zero_division=0))
        try:
            from sklearn.preprocessing import label_binarize
            y_test_bin = label_binarize(y_test_arr, classes=range(n_classes))
            test_metrics["avg_precision"] = float(average_precision_score(y_test_bin, final_test_probs, average="macro"))
        except Exception:
            test_metrics["avg_precision"] = 0.5
    else:
        final_test_probs_pos = final_test_probs[:, 1] if final_test_probs.ndim == 2 and final_test_probs.shape[1] > 1 else final_test_probs
        try:
            test_metrics["auc"] = float(roc_auc_score(y_test_arr, final_test_probs_pos))
        except Exception:
            test_metrics["auc"] = 0.5
        test_metrics["f1_macro"] = float(f1_score(y_test_arr, final_test_preds, average="macro"))
        test_metrics["mcc"] = float(matthews_corrcoef(y_test_arr, final_test_preds))
        test_metrics["precision"] = float(precision_score(y_test_arr, final_test_preds, zero_division=0))
        test_metrics["recall"] = float(recall_score(y_test_arr, final_test_preds, zero_division=0))
        try:
            test_metrics["avg_precision"] = float(average_precision_score(y_test_arr, final_test_probs_pos))
        except Exception:
            test_metrics["avg_precision"] = 0.5
            
    # Compute test AUC of the best single level-0 model
    best_l0_name = max(oof_data["oof_auc_per_model"], key=oof_data["oof_auc_per_model"].get)
    best_l0_test_preds = test_preds[best_l0_name].values
    
    if n_classes > 2:
        best_l0_test_preds_arr = np.array([np.array(p) for p in best_l0_test_preds])
        try:
            best_l0_test_auc = float(roc_auc_score(y_test_arr, best_l0_test_preds_arr, multi_class="ovr", average="macro"))
        except Exception:
            best_l0_test_auc = 0.5
    else:
        try:
            best_l0_test_auc = float(roc_auc_score(y_test_arr, best_l0_test_preds))
        except Exception:
            best_l0_test_auc = 0.5
            
    improvement = test_metrics["auc"] - best_l0_test_auc
    
    logger.info(
        f"Ensemble AUC {test_metrics['auc']:.4f} vs best single model {best_l0_name} AUC {best_l0_test_auc:.4f}, "
        f"Improvement: {improvement:+.4f}"
    )
    
    # 4. Log to MLflow
    mlflow.set_experiment(mlflow_experiment)
    with mlflow.start_run(run_name=f"StackingEnsemble_{dataset_name}"):
        mlflow.log_param("meta_learner", best_candidate)
        mlflow.log_param("dataset", dataset_name)
        mlflow.log_param("level0_models", ",".join(level0_model_names))
        
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metric("best_l0_test_auc", best_l0_test_auc)
        mlflow.log_metric("ensemble_improvement", improvement)
        
        # Log weights
        weights_report = ensemble.get_level0_weights_report()
        for idx, row in weights_report.iterrows():
            mlflow.log_param(f"weight_{row['level0_model']}", row["weight_in_ensemble"])
            
        # Save weights CSV report
        report_dir = Path("data/processed/ensemble")
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{dataset_name}_weights_report.csv"
        weights_report.to_csv(report_path, index=False)
        mlflow.log_artifact(str(report_path))
        
        # Save fitted model
        models_dir = Path("data/processed/models")
        models_dir.mkdir(parents=True, exist_ok=True)
        save_path = models_dir / f"{dataset_name}_stacking_ensemble.joblib"
        ensemble.save(str(save_path))
        mlflow.log_artifact(str(save_path))
        
    return ensemble


def run_all_datasets() -> None:
    """Executes the complete Stacking Ensemble workflow across all five datasets."""
    datasets = ["uci_heart_disease", "pima_indians_diabetes", "framingham_heart_study", "kaggle_symptom_disease", "mimic_iv"]
    summary_rows = []
    
    # Verify outputs directory
    Path("data/processed/results").mkdir(parents=True, exist_ok=True)
    
    for name in datasets:
        logger.info(f"\n========================================================")
        logger.info(f"      STARTING STACKING ENSEMBLE FOR: {name.upper()}")
        logger.info(f"========================================================")
        
        try:
            # 1. Load split data
            X_train, X_val, X_test, y_train, y_val, y_test = get_splits_for_dataset(name)
            
            # Combine train and val splits for CV
            if isinstance(X_train, pd.DataFrame):
                X_train_val = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
                y_train_val = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
            else:
                X_train_val = np.concatenate([X_train, X_val], axis=0)
                y_train_val = np.concatenate([y_train, y_val])
                
            # 2. Configure level-0 models
            from src.models.classical import ClinicalXGBoost, ClinicalRandomForest, ClinicalLightGBM
            from src.models.tabnet_model import ClinicalTabNet
            
            # Scale down configs for tests to run fast
            if "PYTEST_CURRENT_TEST" in os.environ:
                n_est = 5
            else:
                n_est = 100
                
            if name == "mimic_iv":
                from src.models.lstm_model import ClinicalLSTM
                level0_models = {
                    "XGBoost": (ClinicalXGBoost, {"n_estimators": n_est, "n_jobs": 1}),
                    "RandomForest": (ClinicalRandomForest, {"n_estimators": n_est}),
                    "LightGBM": (ClinicalLightGBM, {"n_estimators": n_est}),
                    "TabNet": (ClinicalTabNet, {"n_features": X_train_val.shape[1] * X_train_val.shape[2], "n_classes": 2, "task": "binary"}),
                    "LSTM": (
                        ClinicalLSTM,
                        {
                            "input_size": X_train_val.shape[2],
                            "hidden_size": 32,
                            "num_layers": 1,
                            "dropout": 0.1,
                            "bidirectional": True,
                            "n_classes": 1
                        }
                    )
                }
            elif name == "kaggle_symptom_disease":
                level0_models = {
                    "XGBoost": (ClinicalXGBoost, {"n_estimators": n_est, "n_jobs": 1}),
                    "RandomForest": (ClinicalRandomForest, {"n_estimators": n_est}),
                    "LightGBM": (ClinicalLightGBM, {"n_estimators": n_est})
                }
            else:
                n_feats = X_train_val.shape[1]
                n_classes = len(np.unique(y_train_val))
                task = "multiclass" if n_classes > 2 else "binary"
                
                level0_models = {
                    "XGBoost": (ClinicalXGBoost, {"n_estimators": n_est, "n_jobs": 1}),
                    "RandomForest": (ClinicalRandomForest, {"n_estimators": n_est}),
                    "LightGBM": (ClinicalLightGBM, {"n_estimators": n_est}),
                    "TabNet": (ClinicalTabNet, {"n_features": n_feats, "n_classes": n_classes, "task": task})
                }
                
            # 3. Generate out-of-fold predictions
            generator = OOFGenerator(name, X_train_val, y_train_val, n_splits=3, random_state=42)
            oof_data = generator.generate_all_oof(level0_models, X_test, y_test)
            
            # 4. Train stacking ensemble meta-learner
            ensemble = train_stacking_ensemble(name, oof_data)
            
            # 5. Compile metrics for summary report
            best_l0_name = max(oof_data["oof_auc_per_model"], key=oof_data["oof_auc_per_model"].get)
            
            test_preds = oof_data["test_preds"]
            y_test_arr = np.asarray(y_test)
            
            if len(np.unique(y_train_val)) > 2:
                best_l0_test_preds_arr = np.array([np.array(p) for p in test_preds[best_l0_name].values])
                try:
                    best_l0_test_auc = float(roc_auc_score(y_test_arr, best_l0_test_preds_arr, multi_class="ovr", average="macro"))
                except Exception:
                    best_l0_test_auc = 0.5
            else:
                try:
                    best_l0_test_auc = float(roc_auc_score(y_test_arr, test_preds[best_l0_name].values))
                except Exception:
                    best_l0_test_auc = 0.5
                    
            ensemble_probs = ensemble.predict_proba(test_preds)
            if len(np.unique(y_train_val)) > 2:
                try:
                    ensemble_auc = float(roc_auc_score(y_test_arr, ensemble_probs, multi_class="ovr", average="macro"))
                except Exception:
                    ensemble_auc = 0.5
            else:
                try:
                    ensemble_auc = float(roc_auc_score(y_test_arr, ensemble_probs[:, 1] if ensemble_probs.ndim == 2 and ensemble_probs.shape[1] > 1 else ensemble_probs))
                except Exception:
                    ensemble_auc = 0.5
                    
            improvement = ensemble_auc - best_l0_test_auc
            
            summary_rows.append({
                "Dataset": name,
                "Best Level-0": best_l0_name,
                "Best L0 AUC": round(best_l0_test_auc, 4),
                "Ensemble AUC": round(ensemble_auc, 4),
                "Meta-Learner": ensemble.meta_learner,
                "Improvement": round(improvement, 4)
            })
            
        except Exception as e:
            logger.error(f"Stacking ensemble execution pipeline failed for dataset '{name}': {e}", exc_info=True)
            
    # Print and save summary
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 100)
    print("                      CLINICALMIND PHASE 5 STACKING ENSEMBLE SUMMARY")
    print("=" * 100)
    print(df_summary.to_string(index=False))
    print("=" * 100 + "\n")
    
    summary_path = Path("data/processed/results/phase5_ensemble_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    logger.info(f"Saved ensemble summary report to {summary_path}")


if __name__ == "__main__":
    run_all_datasets()

import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import mlflow

from src.models.lstm_model import ClinicalLSTM
from src.data.mimic_loader import MIMICLoader
from src.training.data_loaders import SequenceDataset
from src.training.trainer import ClinicalTrainer
from src.utils.logger import get_logger

logger = get_logger()

def create_mock_mimic_data(dest_dir: Path, n_patients: int = 150) -> None:
    """Generates a mock MIMIC-IV dataset directory structure for local training and testing.

    Args:
        dest_dir: Root directory to save the mock tables.
        n_patients: Number of mock patients/stays to simulate.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    required_files = ["patients.csv", "admissions.csv", "icustays.csv", "chartevents.csv", "labevents.csv", "diagnoses_icd.csv"]
    if all((dest_dir / f).exists() for f in required_files):
        logger.info(f"Mock MIMIC-IV files already exist at {dest_dir}")
        return

    logger.info(f"Generating mock MIMIC-IV dataset at {dest_dir} for {n_patients} patients...")
    
    subject_ids = list(range(10001, 10001 + n_patients))
    hadm_ids = list(range(20001, 20001 + n_patients))
    stay_ids = list(range(30001, 30001 + n_patients))
    
    # 1. patients.csv
    patients_df = pd.DataFrame({
        "subject_id": subject_ids,
        "gender": np.random.choice(["M", "F"], size=n_patients),
        "anchor_age": np.random.randint(18, 90, size=n_patients),
        "anchor_year": np.random.randint(2150, 2180, size=n_patients)
    })
    patients_df.to_csv(dest_dir / "patients.csv", index=False)
    
    # 2. admissions.csv (mortality is hospital_expire_flag)
    # ICU mortality is ~10% positive rate
    expire_flags = np.random.choice([0, 1], p=[0.9, 0.1], size=n_patients)
    # Ensure there is at least one positive and one negative sample to prevent division by zero or stratify errors
    if np.sum(expire_flags) == 0:
        expire_flags[0] = 1
    elif np.sum(expire_flags) == n_patients:
        expire_flags[0] = 0
        
    admissions_df = pd.DataFrame({
        "subject_id": subject_ids,
        "hadm_id": hadm_ids,
        "admittime": ["2150-01-01 12:00:00"] * n_patients,
        "dischtime": ["2150-01-05 12:00:00"] * n_patients,
        "deathtime": [np.nan] * n_patients,
        "admission_type": np.random.choice(["EMERGENCY", "ELECTIVE", "URGENT"], size=n_patients),
        "insurance": np.random.choice(["Medicare", "Medicaid", "Other"], size=n_patients),
        "hospital_expire_flag": expire_flags
    })
    admissions_df.to_csv(dest_dir / "admissions.csv", index=False)
    
    # 3. icustays.csv
    icustays_df = pd.DataFrame({
        "subject_id": subject_ids,
        "hadm_id": hadm_ids,
        "stay_id": stay_ids,
        "intime": ["2150-01-01 13:00:00"] * n_patients,
        "outtime": ["2150-01-05 13:00:00"] * n_patients,
        "los": [4.0] * n_patients
    })
    icustays_df.to_csv(dest_dir / "icustays.csv", index=False)
    
    # 4. chartevents.csv (mimic vital signs)
    # itemids: heart_rate=220045, sysBP=220179, diaBP=220180, spo2=220277, temp=223761, GCS=220739
    vital_itemids = [220045, 220179, 220180, 220277, 223761, 220739]
    chartevents_list = []
    
    for sub_id, h_id, s_id, expired in zip(subject_ids, hadm_ids, stay_ids, expire_flags):
        # Shorter sequences for some patients (variable-length modeling)
        seq_len = np.random.randint(24, 49)
        for h in range(seq_len):
            charttime = pd.to_datetime("2150-01-01 13:00:00") + pd.Timedelta(hours=h)
            for item in vital_itemids:
                # Add synthetic physiological vitals (e.g. higher heart rates for expired patients)
                if item == 220045:  # HR
                    val = np.random.normal(95 if expired else 78, 12)
                elif item == 220179:  # sysBP
                    val = np.random.normal(105 if expired else 120, 15)
                elif item == 220180:  # diaBP
                    val = np.random.normal(65 if expired else 78, 10)
                elif item == 220277:  # SpO2
                    val = np.random.uniform(90, 97) if expired else np.random.uniform(96, 100)
                elif item == 223761:  # Temp
                    val = np.random.normal(38.0 if expired else 36.8, 0.6)
                else:  # GCS
                    val = np.random.choice([8, 11, 14], p=[0.4, 0.4, 0.2]) if expired else np.random.choice([14, 15], p=[0.1, 0.9])
                
                chartevents_list.append({
                    "subject_id": sub_id,
                    "hadm_id": h_id,
                    "stay_id": s_id,
                    "charttime": str(charttime),
                    "itemid": item,
                    "valuenum": val
                })
                
    chartevents_df = pd.DataFrame(chartevents_list)
    chartevents_df.to_csv(dest_dir / "chartevents.csv", index=False)
    
    # 5. labevents.csv (required by MIMICLoader, even if empty/minimal)
    lab_df = pd.DataFrame({
        "subject_id": [10001],
        "hadm_id": [20001],
        "charttime": ["2150-01-01 14:00:00"],
        "itemid": [50912],
        "valuenum": [1.0]
    })
    lab_df.to_csv(dest_dir / "labevents.csv", index=False)
    
    # 6. diagnoses_icd.csv (required by MIMICLoader)
    diag_df = pd.DataFrame({
        "subject_id": [10001],
        "hadm_id": [20001],
        "icd_code": ["4019"],
        "icd_version": [9]
    })
    diag_df.to_csv(dest_dir / "diagnoses_icd.csv", index=False)


def train_lstm(
    mimic_dir: str,
    mlflow_experiment_name: str = "ClinicalMind/LSTM",
    epochs: int = 50,
    patience: int = 10
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Loads MIMIC-IV patient sequences, trains ClinicalLSTM with attention, and visualizes attention.

    Args:
        mimic_dir: Path to directory containing MIMIC-IV tables.
        mlflow_experiment_name: MLflow experiment namespace.

    Returns:
        Tuple[Dict[str, float], Dict[str, float]]: Validation metrics, Test metrics.
    """
    logger.info(f"Starting LSTM sequence model pipeline using mimic_dir: {mimic_dir}")
    
    # 1. Ensure mimic raw directory exists and contains files; create mock files if missing
    mimic_path = Path(mimic_dir)
    if not mimic_path.exists() or not list(mimic_path.glob("*.csv")):
        logger.info(f"MIMIC-IV raw directory empty or missing. Generating mock sequence cohort...")
        create_mock_mimic_data(mimic_path, n_patients=200)

    # 2. Instantiate and run MIMICLoader
    loader = MIMICLoader()
    
    logger.info("Loading patient cohort...")
    cohort = loader.load_cohort(mimic_dir, max_patients=5000, dry_run=False)
    
    subject_ids = list(cohort["subject_id"].unique())
    stay_ids = list(cohort["stay_id"].unique())
    n_patients = len(stay_ids)
    
    logger.info(f"Loaded cohort with {n_patients} ICU stays.")

    # itemids: heart_rate, sysBP, diaBP, spo2, temperature, GCS (6 vitals)
    vital_itemids = [220045, 220179, 220180, 220277, 223761, 220739]
    chartevents_path = loader._locate_file(mimic_dir, "chartevents.csv")
    
    logger.info("Loading chunked hourly vitals...")
    vitals = loader.load_vitals_chunked(
        chartevents_path=chartevents_path,
        subject_ids=subject_ids,
        itemids=vital_itemids,
        chunksize=100000,
        dry_run=False
    )

    # Reindex vitals to include all combinations of stay_id and hour_bin from 0 to 47
    logger.info("Reindexing vitals pivot to full 48-hour sequence format...")
    full_index = pd.MultiIndex.from_product(
        [stay_ids, range(48)], 
        names=["stay_id", "hour_bin"]
    )
    vitals_reindexed = vitals.reindex(full_index)

    # Forward-fill within patient stay, then backward-fill, then fill remainders with 0.0
    vitals_filled = vitals_reindexed.groupby("stay_id", group_keys=False).ffill().bfill().fillna(0.0)

    # Ensure all 6 columns are present and ordered
    for itemid in vital_itemids:
        if itemid not in vitals_filled.columns:
            vitals_filled[itemid] = 0.0
            
    vitals_ordered = vitals_filled[vital_itemids]

    # Convert to 3D shape (n_patients, 48, 6)
    X_seq = vitals_ordered.values.reshape(n_patients, 48, len(vital_itemids))
    
    # Align target y (hospital_expire_flag)
    cohort_aligned = cohort.set_index("stay_id").reindex(stay_ids).reset_index()
    y = cohort_aligned["hospital_expire_flag"].values.astype(int)

    # 3. Stratified Split (train=70%, val=15%, test=15%)
    from sklearn.model_selection import train_test_split
    
    if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 2:
        train_idx, test_val_idx, y_train, y_test_val = train_test_split(
            np.arange(n_patients), y, test_size=0.30, random_state=42, stratify=y
        )
        val_idx, test_idx, y_val, y_test = train_test_split(
            test_val_idx, y_test_val, test_size=0.50, random_state=42, stratify=y_test_val
        )
    else:
        # Fallback for small or unstratifiable classes (e.g. very small sample sizes)
        train_idx, test_val_idx, y_train, y_test_val = train_test_split(
            np.arange(n_patients), y, test_size=0.30, random_state=42
        )
        val_idx, test_idx, y_val, y_test = train_test_split(
            test_val_idx, y_test_val, test_size=0.50, random_state=42
        )

    X_train, y_train = X_seq[train_idx], y[train_idx]
    X_val, y_val = X_seq[val_idx], y[val_idx]
    X_test, y_test = X_seq[test_idx], y[test_idx]

    logger.info(f"Data Splits: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

    # 4. Setup SequenceDataset & Dataloader
    # Batch size 64 (sequences are memory-intensive)
    train_dataset = SequenceDataset(X_train, y_train)
    val_dataset = SequenceDataset(X_val, y_val)
    test_dataset = SequenceDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    # Compute BCE positive weight to handle class imbalance (mortality is ~10%)
    num_pos = int(np.sum(y_train))
    num_neg = len(y_train) - num_pos
    pos_weight_val = num_neg / num_pos if num_pos > 0 else 1.0
    logger.info(f"Class counts: Positive={num_pos}, Negative={num_neg} | pos_weight = {pos_weight_val:.4f}")

    # 5. Initialize model, optimizer, scheduler, criterion
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using training device: {device}")
    
    model = ClinicalLSTM(
        input_size=6,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        n_classes=1
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=torch.device(device)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    # 6. Instantiate Trainer and Fit model
    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device
    )

    models_dir = Path("data/processed/models")
    plots_dir = Path("data/processed/plots")
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / "mimic_lstm_best.pt"

    mlflow.set_experiment(mlflow_experiment_name)
    with mlflow.start_run(run_name="MIMIC_ClinicalLSTM") as run:
        # Log model hyperparams
        mlflow.log_params({
            "model_type": "LSTM",
            "input_size": 6,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.3,
            "bidirectional": True,
            "optimizer": "AdamW",
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "scheduler": "CosineAnnealingLR",
            "patience": 10,
            "batch_size": 64
        })

        logger.info("Fitting ClinicalLSTM model with early stopping on validation AUC...")
        trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            patience=patience,
            checkpoint_path=str(checkpoint_path)
        )

        # Load best checkpoint weights
        logger.info(f"Loading best weights from {checkpoint_path} for final evaluation...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()

        # Evaluate performance on val and test
        val_metrics = trainer.evaluate(val_loader)
        test_metrics = trainer.evaluate(test_loader)

        logger.info(f"Final Validation Metrics: {val_metrics}")
        logger.info(f"Final Test Metrics: {test_metrics}")

        # Log test metrics to MLflow
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("model_type", "lstm")
        mlflow.set_tag("dataset", "mimic_iv")

        # 7. Extract temporal attention weights for the test set
        logger.info("Extracting temporal attention weights for positive vs negative test cohorts...")
        all_attns = []
        all_y = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                _, attn = model(X_batch)
                all_attns.append(attn.cpu().numpy())
                all_y.append(y_batch.numpy())
                
        attns = np.concatenate(all_attns, axis=0) # shape (N_test, 48)
        ys = np.concatenate(all_y, axis=0) # shape (N_test,)

        # Average weights per timestep
        pos_attn = attns[ys == 1].mean(axis=0) if np.sum(ys == 1) > 0 else np.zeros(48)
        neg_attn = attns[ys == 0].mean(axis=0) if np.sum(ys == 0) > 0 else np.zeros(48)

        # Plot comparison heatmap
        heatmap_data = np.stack([pos_attn, neg_attn], axis=0)
        df_heatmap = pd.DataFrame(
            heatmap_data,
            index=["Mortality Positive (Deceased)", "Mortality Negative (Survived)"],
            columns=[f"H{i+1}" for i in range(48)]
        )

        attention_plot_path = plots_dir / "mimic_lstm_attention.png"
        
        plt.figure(figsize=(16, 4))
        sns.heatmap(
            df_heatmap,
            cmap="YlOrRd",
            annot=False,
            cbar=True,
            linewidths=0.5
        )
        plt.title("ClinicalLSTM: Average Temporal Attention Weights Over 48 ICU Hours")
        plt.xlabel("ICU Stay Hour")
        plt.ylabel("Test Cohort")
        plt.tight_layout()
        plt.savefig(attention_plot_path, dpi=150)
        plt.close()

        logger.info(f"Saved temporal attention heatmap to {attention_plot_path}")
        
        # Log heatmap plot as an artifact in MLflow
        mlflow.log_artifact(str(attention_plot_path))
        # Log model file as an artifact
        mlflow.log_artifact(str(checkpoint_path))
        logger.info("Log artifacts successfully to MLflow.")

    return val_metrics, test_metrics


if __name__ == "__main__":
    train_lstm(mimic_dir="data/raw/mimic-iv")

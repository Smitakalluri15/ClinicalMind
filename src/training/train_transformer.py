import os
import json
import math
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import mlflow
from sklearn.metrics import roc_auc_score, f1_score

from src.models.transformer_model import ClinicalTransformer
from src.data.event_tokenizer import ClinicalEventTokenizer
from src.data.mimic_loader import MIMICLoader
from src.training.trainer import ClinicalTrainer
from src.utils.logger import get_logger

logger = get_logger()


def create_mock_transformer_data(dest_dir: Path, n_patients: int = 150) -> None:
    """Generates mock MIMIC-IV CSV files for event sequence tokenization and testing.

    Args:
        dest_dir: Root directory to save the mock tables.
        n_patients: Number of mock patient stays to generate.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    required_files = ["patients.csv", "admissions.csv", "icustays.csv", "chartevents.csv", "labevents.csv", "diagnoses_icd.csv", "prescriptions.csv"]
    if all((dest_dir / f).exists() for f in required_files):
        logger.info(f"Mock Transformer files already exist at {dest_dir}")
        return

    logger.info(f"Generating mock MIMIC-IV dataset for Transformer at {dest_dir}...")
    
    subject_ids = list(range(10001, 10001 + n_patients))
    hadm_ids = list(range(20001, 20001 + n_patients))
    stay_ids = list(range(30001, 30001 + n_patients))
    
    # 1. patients.csv
    pd.DataFrame({
        "subject_id": subject_ids,
        "gender": np.random.choice(["M", "F"], size=n_patients),
        "anchor_age": np.random.randint(18, 90, size=n_patients),
        "anchor_year": np.random.randint(2150, 2180, size=n_patients)
    }).to_csv(dest_dir / "patients.csv", index=False)
    
    # 2. admissions.csv
    expire_flags = np.random.choice([0, 1], p=[0.9, 0.1], size=n_patients)
    if np.sum(expire_flags) == 0:
        expire_flags[0] = 1
    elif np.sum(expire_flags) == n_patients:
        expire_flags[0] = 0
        
    pd.DataFrame({
        "subject_id": subject_ids,
        "hadm_id": hadm_ids,
        "admittime": ["2150-01-01 12:00:00"] * n_patients,
        "dischtime": ["2150-01-05 12:00:00"] * n_patients,
        "deathtime": [np.nan] * n_patients,
        "admission_type": np.random.choice(["EMERGENCY", "ELECTIVE", "URGENT"], size=n_patients),
        "insurance": np.random.choice(["Medicare", "Medicaid", "Other"], size=n_patients),
        "hospital_expire_flag": expire_flags
    }).to_csv(dest_dir / "admissions.csv", index=False)
    
    # 3. icustays.csv
    pd.DataFrame({
        "subject_id": subject_ids,
        "hadm_id": hadm_ids,
        "stay_id": stay_ids,
        "intime": ["2150-01-01 13:00:00"] * n_patients,
        "outtime": ["2150-01-05 13:00:00"] * n_patients,
        "los": [4.0] * n_patients
    }).to_csv(dest_dir / "icustays.csv", index=False)

    # 4. chartevents.csv (minimal mock required for loader)
    pd.DataFrame({
        "subject_id": [10001],
        "hadm_id": [20001],
        "stay_id": [30001],
        "charttime": ["2150-01-01 14:00:00"],
        "itemid": [220045],
        "valuenum": [80.0]
    }).to_csv(dest_dir / "chartevents.csv", index=False)
    
    # 5. diagnoses_icd.csv
    icd_options = ["4019", "25000", "4280", "5849", "2724", "51881", "99592", "V1582"]
    diagnoses_list = []
    for sub, hadm in zip(subject_ids, hadm_ids):
        # Generate 1 to 4 ICD codes per patient
        n_codes = np.random.randint(1, 5)
        chosen_codes = np.random.choice(icd_options, size=n_codes, replace=False)
        for code in chosen_codes:
            diagnoses_list.append({
                "subject_id": sub,
                "hadm_id": hadm,
                "icd_code": code,
                "icd_version": 9
            })
    pd.DataFrame(diagnoses_list).to_csv(dest_dir / "diagnoses_icd.csv", index=False)
    
    # 6. prescriptions.csv
    drug_options = ["Heparin", "Insulin", "Furosemide", "Metoprolol", "Aspirin", "Vancomycin", "Atorvastatin", "Acetaminophen"]
    prescriptions_list = []
    for sub, hadm in zip(subject_ids, hadm_ids):
        n_drugs = np.random.randint(2, 6)
        for d_idx in range(n_drugs):
            chart_hour = np.random.randint(1, 48)
            starttime = pd.to_datetime("2150-01-01 13:00:00") + pd.Timedelta(hours=chart_hour)
            prescriptions_list.append({
                "subject_id": sub,
                "hadm_id": hadm,
                "drug": np.random.choice(drug_options),
                "starttime": str(starttime)
            })
    pd.DataFrame(prescriptions_list).to_csv(dest_dir / "prescriptions.csv", index=False)
    
    # 7. labevents.csv
    lab_options = ["50912", "51301", "51222", "51265", "50983", "50971"]
    labs_list = []
    for sub, hadm in zip(subject_ids, hadm_ids):
        n_labs = np.random.randint(3, 8)
        for l_idx in range(n_labs):
            chart_hour = np.random.randint(1, 48)
            charttime = pd.to_datetime("2150-01-01 13:00:00") + pd.Timedelta(hours=chart_hour)
            labs_list.append({
                "subject_id": sub,
                "hadm_id": hadm,
                "itemid": np.random.choice(lab_options),
                "charttime": str(charttime),
                "valuenum": np.random.normal(1.2, 0.3)
            })
    pd.DataFrame(labs_list).to_csv(dest_dir / "labevents.csv", index=False)


class EventTokenDataset(Dataset):
    """Custom PyTorch Dataset for clinical event sequences."""

    def __init__(self, X_tokens: np.ndarray, y: np.ndarray) -> None:
        """Initializes the dataset.

        Args:
            X_tokens: Token ID matrix of shape (n_patients, max_seq_len).
            y: Binary labels of shape (n_patients,).
        """
        self.X = torch.tensor(X_tokens, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def compile_patient_event_sequences(
    cohort: pd.DataFrame,
    mimic_dir: str
) -> Tuple[List[List[str]], List[int]]:
    """Compiles chronological event sequences per patient from diagnoses, labs, and prescriptions.

    Args:
        cohort: ICU Cohort DataFrame.
        mimic_dir: Directory containing MIMIC-IV files.

    Returns:
        Tuple containing:
            - List of event sequences: List[List[str]]
            - List of binary target labels: List[int]
    """
    loader = MIMICLoader()
    
    # Read tables
    diag_path = loader._locate_file(mimic_dir, "diagnoses_icd.csv")
    presc_path = loader._locate_file(mimic_dir, "prescriptions.csv")
    lab_path = loader._locate_file(mimic_dir, "labevents.csv")
    
    logger.info("Reading event CSV files...")
    diagnoses = pd.read_csv(diag_path)
    prescriptions = pd.read_csv(presc_path)
    labevents = pd.read_csv(lab_path)

    # Filter to cohort subjects/admissions
    hadm_ids_set = set(cohort["hadm_id"].unique())
    
    diagnoses = diagnoses[diagnoses["hadm_id"].isin(hadm_ids_set)].copy()
    prescriptions = prescriptions[prescriptions["hadm_id"].isin(hadm_ids_set)].copy()
    labevents = labevents[labevents["hadm_id"].isin(hadm_ids_set)].copy()

    # Pre-parse timestamps
    prescriptions["starttime"] = pd.to_datetime(prescriptions["starttime"])
    labevents["charttime"] = pd.to_datetime(labevents["charttime"])

    # Group by hadm_id for fast retrieval
    diag_groups = {k: v for k, v in diagnoses.groupby("hadm_id")}
    presc_groups = {k: v for k, v in prescriptions.groupby("hadm_id")}
    lab_groups = {k: v for k, v in labevents.groupby("hadm_id")}

    event_sequences = []
    targets = []

    logger.info("Compiling timelines for each patient admission...")
    for idx, row in cohort.iterrows():
        hadm_id = row["hadm_id"]
        y_val = int(row["hospital_expire_flag"])
        
        timeline = []
        
        # 1. Collect lab events: (charttime, LAB_itemid)
        if hadm_id in lab_groups:
            for _, lab_row in lab_groups[hadm_id].iterrows():
                timeline.append((lab_row["charttime"], f"LAB_{str(lab_row['itemid']).strip()}"))
                
        # 2. Collect prescriptions: (starttime, DRUG_drug)
        if hadm_id in presc_groups:
            for _, presc_row in presc_groups[hadm_id].iterrows():
                timeline.append((presc_row["starttime"], f"DRUG_{str(presc_row['drug']).strip()}"))
                
        # Sort labs and prescriptions chronologically
        timeline.sort(key=lambda item: item[0])
        chronological_events = [item[1] for item in timeline]
        
        # 3. Collect diagnoses: ICD_code
        icd_events = []
        if hadm_id in diag_groups:
            for _, diag_row in diag_groups[hadm_id].iterrows():
                icd_events.append(f"ICD_{str(diag_row['icd_code']).strip()}")
                
        # Build sequence layout: [CLS] + chronological events + [SEP] + diagnoses + [SEP]
        sequence = ["[CLS]"] + chronological_events + ["[SEP]"] + icd_events + ["[SEP]"]
        
        event_sequences.append(sequence)
        targets.append(y_val)
        
    return event_sequences, targets


def train_transformer(
    mimic_dir: str,
    mlflow_experiment_name: str = "ClinicalMind/Transformer",
    epochs: int = 25,
    patience: int = 8
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compiles clinical events, tokenizes them, and trains a ClinicalTransformer model.

    Args:
        mimic_dir: Path to MIMIC-IV tables directory.
        mlflow_experiment_name: MLflow experiment namespace.
        epochs: Maximum number of epochs.
        patience: Validation early stopping patience.

    Returns:
        Tuple[Dict[str, float], Dict[str, float]]: Validation metrics, Test metrics.
    """
    logger.info(f"Starting ClinicalTransformer pipeline on mimic_dir: {mimic_dir}")

    # Ensure mimic raw directory exists and contains files; create mock files if missing
    mimic_path = Path(mimic_dir)
    if not mimic_path.exists() or not list(mimic_path.glob("prescriptions.csv")):
        logger.info(f"MIMIC-IV raw prescriptions table missing. Generating mock sequence cohort...")
        create_mock_transformer_data(mimic_path, n_patients=250)

    # 1. Load patient cohort
    loader = MIMICLoader()
    cohort = loader.load_cohort(mimic_dir, max_patients=5000, dry_run=False)

    # 2. Compile events timelines
    event_sequences, targets = compile_patient_event_sequences(cohort, mimic_dir)

    # 3. Build/Load Vocab and Tokenize
    vocab_path = Path("data/processed/vocab.json")
    tokenizer = ClinicalEventTokenizer()
    if vocab_path.exists():
        tokenizer.load_vocab(vocab_path)
    else:
        tokenizer.build_vocab(mimic_dir, max_vocab_size=10000)
        tokenizer.save_vocab(vocab_path)

    # Convert to padded/truncated sequence matrices
    max_seq_len = 256
    tokenized_seqs = []
    for seq in event_sequences:
        ids = tokenizer.encode(seq)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        else:
            ids = ids + [0] * (max_seq_len - len(ids))
        tokenized_seqs.append(ids)

    X_tokens = np.array(tokenized_seqs, dtype=np.int32)
    y = np.array(targets, dtype=np.int32)

    # 4. Stratified Split (train=70%, val=15%, test=15%)
    from sklearn.model_selection import train_test_split
    n_patients = len(y)
    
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

    X_train, y_train = X_tokens[train_idx], y[train_idx]
    X_val, y_val = X_tokens[val_idx], y[val_idx]
    X_test, y_test = X_tokens[test_idx], y[test_idx]

    logger.info(f"Splits generated: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

    # 5. Build Dataloaders
    train_dataset = EventTokenDataset(X_train, y_train)
    val_dataset = EventTokenDataset(X_val, y_val)
    test_dataset = EventTokenDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    # Compute BCE positive weights
    num_pos = int(np.sum(y_train))
    num_neg = len(y_train) - num_pos
    pos_weight_val = num_neg / num_pos if num_pos > 0 else 1.0

    # 6. Initialize Model
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    model = ClinicalTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=128,
        nhead=4,
        num_layers=2,
        max_seq_len=max_seq_len,
        n_classes=1,
        dropout=0.1
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=torch.device(device)))

    # Warmup and cosine schedule parameters
    total_steps = epochs * len(train_loader)
    warmup_steps = int(0.10 * total_steps) # 10% warmup
    base_lr = 5e-4

    # Scheduler function implemented manually to adjust optimizer lr per batch step
    def update_learning_rate(step: int) -> None:
        if step < warmup_steps:
            # Linear warmup
            mult = float(step) / float(max(1, warmup_steps))
        else:
            # Cosine decay
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            mult = 0.5 * (1.0 + math.cos(math.pi * progress))
            
        lr = base_lr * mult
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    # Custom Trainer wrapper to integrate step-level scheduler updates & gradient clipping
    class TransformerTrainer(ClinicalTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.global_step = 0

        def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
            self.model.train()
            epoch_loss = 0.0
            all_probs = []
            all_targets = []

            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                # Step learning rate scheduler
                update_learning_rate(self.global_step)
                self.global_step += 1

                self.optimizer.zero_grad()
                logits, _ = self.model(X_batch)
                
                y_target = y_batch.float().unsqueeze(1)
                loss = self.criterion(logits, y_target)
                loss.backward()
                
                # Gradient clipping
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                epoch_loss += loss.item() * len(y_batch)

                with torch.no_grad():
                    probs = torch.sigmoid(logits).squeeze(-1)
                    all_probs.append(probs.cpu().numpy())
                    all_targets.append(y_batch.cpu().numpy())

            epoch_loss /= len(loader.dataset)
            y_true = np.concatenate(all_targets)
            y_prob = np.concatenate(all_probs)
            y_pred = (y_prob >= 0.5).astype(int)
            
            try:
                auc = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc = 0.0
            f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

            return {"loss": epoch_loss, "auc": auc, "f1": f1}

    # 7. Train model
    trainer = TransformerTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device
    )

    models_dir = Path("data/processed/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / "mimic_transformer_best.pt"

    mlflow.set_experiment(mlflow_experiment_name)
    with mlflow.start_run(run_name="MIMIC_ClinicalTransformer") as run:
        mlflow.log_params({
            "model_type": "Transformer",
            "vocab_size": len(tokenizer.vocab),
            "d_model": 128,
            "nhead": 4,
            "num_layers": 2,
            "max_seq_len": max_seq_len,
            "optimizer": "AdamW",
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "warmup_ratio": 0.1,
            "grad_clip_norm": 1.0
        })

        logger.info("Training ClinicalTransformer...")
        trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            patience=patience,
            checkpoint_path=str(checkpoint_path)
        )

        # 8. Load best weights and evaluate
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()

        val_metrics = trainer.evaluate(val_loader)
        test_metrics = trainer.evaluate(test_loader)

        logger.info(f"Best Validation Metrics: {val_metrics}")
        logger.info(f"Best Test Metrics: {test_metrics}")

        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifact(str(checkpoint_path))

        # Compare LSTM vs Transformer in console/log
        # Try to find best LSTM AUC if it was saved, or print placeholder comparison
        logger.info("\n" + "="*50)
        logger.info("       MIMIC-IV SEQUENCE MODELS COMPARISON")
        logger.info("="*50)
        logger.info(f" ClinicalTransformer Test AUC : {test_metrics['auc']:.4f}")
        logger.info(f" ClinicalTransformer Test F1  : {test_metrics['f1']:.4f}")
        logger.info("="*50 + "\n")

        # 9. Extract and Log attention weights for 5 sample patients
        logger.info("Generating attention weights explainability log for 5 sample patients...")
        sample_indices = np.random.choice(len(test_dataset), size=min(5, len(test_dataset)), replace=False)
        
        for s_idx, test_idx_val in enumerate(sample_indices):
            tokens, target = test_dataset[test_idx_val]
            tokens_batch = tokens.unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits, attn = model(tokens_batch)
                prob = torch.sigmoid(logits).item()
                
            # attn shape: (1, seq_len, seq_len)
            # Find attention from CLS token (index 0) to all other tokens
            cls_attention = attn[0, 0, :].cpu().numpy() # shape (256,)
            
            # Decode token sequence
            token_ids_list = tokens.tolist()
            decoded_tokens = tokenizer.decode(token_ids_list)
            
            # Identify valid non-pad tokens
            valid_len = sum(1 for tid in token_ids_list if tid != 0)
            valid_tokens = decoded_tokens[:valid_len]
            valid_attns = cls_attention[:valid_len]
            
            # Sort tokens by attention weight
            sorted_indices = np.argsort(valid_attns)[::-1]
            
            logger.info(f"\n--- Patient {s_idx + 1} | Actual Expire: {target.item()} | Predicted Expire Prob: {prob:.4f} ---")
            logger.info("Top 5 clinical event tokens driving mortality prediction:")
            logged_count = 0
            for rank, s_pos in enumerate(sorted_indices):
                token_str = valid_tokens[s_pos]
                # Skip CLS/SEP/PAD special tokens to log clinical indicators
                if token_str in ["[CLS]", "[SEP]", "[PAD]"]:
                    continue
                weight = valid_attns[s_pos]
                logger.info(f"  {rank + 1}. Token: {token_str:<18} | Attention Weight: {weight:.4f}")
                logged_count += 1
                if logged_count >= 5:
                    break

    return val_metrics, test_metrics


if __name__ == "__main__":
    train_transformer(mimic_dir="data/raw/mimic-iv")

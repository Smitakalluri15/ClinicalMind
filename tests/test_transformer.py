import os
import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from src.data.event_tokenizer import ClinicalEventTokenizer
from src.models.transformer_model import ClinicalTransformer
from src.training.train_transformer import train_transformer, create_mock_transformer_data


def test_tokenizer_workflow(tmp_path):
    # 1. Create mini mock files
    mimic_dir = tmp_path / "mimic"
    mimic_dir.mkdir()
    
    # diagnoses
    pd.DataFrame({
        "subject_id": [10001, 10002],
        "hadm_id": [20001, 20002],
        "icd_code": ["4019", "25000"]
    }).to_csv(mimic_dir / "diagnoses_icd.csv", index=False)
    
    # prescriptions
    pd.DataFrame({
        "subject_id": [10001, 10002],
        "hadm_id": [20001, 20002],
        "drug": ["Heparin", "Insulin"],
        "starttime": ["2150-01-01 13:00:00", "2150-01-01 14:00:00"]
    }).to_csv(mimic_dir / "prescriptions.csv", index=False)
    
    # labevents
    pd.DataFrame({
        "subject_id": [10001, 10002],
        "hadm_id": [20001, 20002],
        "itemid": [50912, 51301],
        "charttime": ["2150-01-01 13:30:00", "2150-01-01 14:30:00"]
    }).to_csv(mimic_dir / "labevents.csv", index=False)

    tokenizer = ClinicalEventTokenizer()
    tokenizer.build_vocab(str(mimic_dir), max_vocab_size=20)
    
    # Verify vocab size and reserved special tokens
    assert len(tokenizer.vocab) == 10  # 4 special + 2 ICD + 2 DRUG + 2 LAB
    assert tokenizer.vocab["[PAD]"] == 0
    assert tokenizer.vocab["[CLS]"] == 1
    assert tokenizer.vocab["[SEP]"] == 2
    assert tokenizer.vocab["[UNK]"] == 3
    
    # Verify prefix patterns
    assert "ICD_4019" in tokenizer.vocab
    assert "DRUG_Heparin" in tokenizer.vocab
    assert "LAB_50912" in tokenizer.vocab

    # Test encoding
    seq = ["[CLS]", "ICD_4019", "DRUG_Heparin", "LAB_NONEXISTENT", "[SEP]"]
    encoded = tokenizer.encode(seq)
    assert encoded[0] == 1  # CLS
    assert encoded[1] == tokenizer.vocab["ICD_4019"]
    assert encoded[2] == tokenizer.vocab["DRUG_Heparin"]
    assert encoded[3] == 3  # UNK
    assert encoded[4] == 2  # SEP
    
    # Test decoding
    decoded = tokenizer.decode(encoded)
    assert decoded[0] == "[CLS]"
    assert decoded[1] == "ICD_4019"
    assert decoded[3] == "[UNK]"

    # Test saving/loading JSON vocab file
    json_path = tmp_path / "vocab.json"
    tokenizer.save_vocab(str(json_path))
    assert json_path.exists()
    
    new_tokenizer = ClinicalEventTokenizer()
    new_tokenizer.load_vocab(str(json_path))
    assert new_tokenizer.vocab == tokenizer.vocab


def test_transformer_forward_shapes():
    vocab_size = 50
    model = ClinicalTransformer(
        vocab_size=vocab_size,
        d_model=64,
        nhead=2,
        num_layers=2,
        max_seq_len=32,
        n_classes=1,
        dropout=0.1
    )
    
    # Input tensor shape: (batch_size, seq_len)
    # Generate token IDs from 1 to vocab_size - 1 to avoid padding masks
    token_ids = torch.randint(1, vocab_size, (8, 32))
    
    # Run forward in eval mode to disable attention weights dropout
    model.eval()
    with torch.no_grad():
        logits, attn_weights = model(token_ids)
    
    # Assert logits and attention weights shapes
    assert logits.shape == (8, 1)
    # attn_weights is from the final layer self-attention, shape: (batch_size, seq_len, seq_len)
    assert attn_weights.shape == (8, 32, 32)
    
    # Attention values per row should sum to 1.0
    row_sums = torch.sum(attn_weights, dim=2)
    assert torch.allclose(row_sums, torch.ones(8, 32), atol=1e-4)


def test_train_transformer_workflow(tmp_path):
    mimic_dir = tmp_path / "mimic-iv"
    mlflow_exp = "ClinicalMind/TestTransformer"
    
    # Run training for 1 epoch and patience 1 for quick validation
    val_metrics, test_metrics = train_transformer(
        mimic_dir=str(mimic_dir),
        mlflow_experiment_name=mlflow_exp,
        epochs=1,
        patience=1
    )
    
    # Check metric formats
    for k in ["loss", "auc", "f1", "mcc", "precision", "recall"]:
        assert k in val_metrics
        assert k in test_metrics
        
    # Check model checkpoint save
    checkpoint_file = Path("data/processed/models/mimic_transformer_best.pt")
    assert checkpoint_file.exists()
    assert checkpoint_file.stat().st_size > 0

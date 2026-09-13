import os
import json
from collections import Counter
from pathlib import Path
from typing import List, Dict, Union, Optional
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger()

class ClinicalEventTokenizer:
    """Tokenizer for transforming clinical events (diagnoses, medications, labs) into token IDs."""

    def __init__(self, vocab: Optional[Dict[str, int]] = None) -> None:
        """Initializes the tokenizer.

        Args:
            vocab: Optional pre-loaded vocabulary mapping token string -> token ID.
        """
        self.special_tokens = {
            "[PAD]": 0,
            "[CLS]": 1,
            "[SEP]": 2,
            "[UNK]": 3
        }
        
        if vocab is not None:
            self.vocab = vocab
        else:
            self.vocab = self.special_tokens.copy()
            
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def _locate_file_case_insensitive(self, mimic_dir: Path, base_name: str) -> Optional[Path]:
        """Searches for a file in the directory case-insensitively, supporting .gz."""
        patterns = [
            base_name,
            f"{base_name}.gz",
            f"**/{base_name}",
            f"**/{base_name}.gz"
        ]
        
        for pattern in patterns:
            # Check direct match
            matches = list(mimic_dir.glob(pattern))
            if matches:
                return matches[0]
            
            # Check lowercase
            matches = list(mimic_dir.glob(pattern.lower()))
            if matches:
                return matches[0]
                
            # Check uppercase
            matches = list(mimic_dir.glob(pattern.upper()))
            if matches:
                return matches[0]
                
        return None

    def build_vocab(self, mimic_dir: Union[str, Path], max_vocab_size: int = 10000) -> None:
        """Scans diagnoses_icd, prescriptions, and labevents files to construct the vocabulary.

        Args:
            mimic_dir: The directory containing MIMIC-IV CSV files.
            max_vocab_size: Maximum vocabulary size including special tokens.
        """
        path = Path(mimic_dir)
        counter = Counter()

        # 1. Scan diagnoses_icd
        diag_path = self._locate_file_case_insensitive(path, "diagnoses_icd.csv")
        if diag_path and diag_path.exists():
            logger.info(f"Scanning diagnoses from {diag_path} for vocabulary...")
            try:
                # Read chunked to prevent OOM
                chunks = pd.read_csv(diag_path, usecols=["icd_code"], chunksize=100000)
                for chunk in chunks:
                    codes = chunk["icd_code"].dropna().astype(str).tolist()
                    counter.update(f"ICD_{c.strip()}" for c in codes)
            except Exception as e:
                logger.warning(f"Error scanning diagnoses_icd: {e}")
        else:
            logger.warning(f"diagnoses_icd.csv not found under {mimic_dir}")

        # 2. Scan prescriptions
        presc_path = self._locate_file_case_insensitive(path, "prescriptions.csv")
        if presc_path and presc_path.exists():
            logger.info(f"Scanning prescriptions from {presc_path} for vocabulary...")
            try:
                chunks = pd.read_csv(presc_path, usecols=["drug"], chunksize=100000)
                for chunk in chunks:
                    drugs = chunk["drug"].dropna().astype(str).tolist()
                    counter.update(f"DRUG_{d.strip()}" for d in drugs)
            except Exception as e:
                logger.warning(f"Error scanning prescriptions: {e}")
        else:
            logger.warning(f"prescriptions.csv not found under {mimic_dir}")

        # 3. Scan labevents
        lab_path = self._locate_file_case_insensitive(path, "labevents.csv")
        if lab_path and lab_path.exists():
            logger.info(f"Scanning labevents from {lab_path} for vocabulary...")
            try:
                chunks = pd.read_csv(lab_path, usecols=["itemid"], chunksize=100000)
                for chunk in chunks:
                    items = chunk["itemid"].dropna().astype(str).tolist()
                    counter.update(f"LAB_{i.strip()}" for i in items)
            except Exception as e:
                logger.warning(f"Error scanning labevents: {e}")
        else:
            logger.warning(f"labevents.csv not found under {mimic_dir}")

        # Construct vocabulary from top-frequency events
        reserved_count = len(self.special_tokens)
        keep_count = max_vocab_size - reserved_count
        most_common = counter.most_common(keep_count)

        self.vocab = self.special_tokens.copy()
        next_idx = reserved_count
        for token, _ in most_common:
            self.vocab[token] = next_idx
            next_idx += 1

        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        logger.info(f"Vocabulary constructed with {len(self.vocab)} tokens (including {reserved_count} special tokens).")

    def encode(self, event_sequence: List[str]) -> List[int]:
        """Encodes a sequence of event strings to their corresponding integer token IDs.

        Args:
            event_sequence: List of clinical event strings.

        Returns:
            List[int]: List of token IDs.
        """
        unk_id = self.special_tokens["[UNK]"]
        return [self.vocab.get(token, unk_id) for token in event_sequence]

    def decode(self, token_ids: List[int]) -> List[str]:
        """Decodes a list of token IDs back into their original string tokens.

        Args:
            token_ids: List of integer token IDs.

        Returns:
            List[str]: List of event strings.
        """
        unk_token = "[UNK]"
        return [self.inv_vocab.get(tid, unk_token) for tid in token_ids]

    def save_vocab(self, path: Union[str, Path]) -> None:
        """Saves the vocabulary mapping to a JSON file.

        Args:
            path: Target file path.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, indent=2)
        logger.info(f"Saved vocabulary to: {p}")

    def load_vocab(self, path: Union[str, Path]) -> None:
        """Loads a vocabulary mapping from a JSON file.

        Args:
            path: Source file path.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Vocabulary file not found at: {p}")
            
        with open(p, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        logger.info(f"Loaded vocabulary with {len(self.vocab)} tokens from: {p}")

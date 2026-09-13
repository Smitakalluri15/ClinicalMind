import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Union, Optional

class ClinicalDataset(Dataset):
    """Custom PyTorch Dataset for 2D tabular clinical datasets."""

    def __init__(self, X: Union[np.ndarray, pd.DataFrame], y: Optional[Union[np.ndarray, pd.Series]] = None) -> None:
        """Initializes the dataset, converting inputs to torch tensors.

        Args:
            X: Input tabular features.
            y: Optional target labels.
        """
        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        if y is not None:
            self.y = torch.tensor(np.array(y), dtype=torch.long)
        else:
            self.y = None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


class SequenceDataset(Dataset):
    """Custom PyTorch Dataset for 3D sequential clinical data (e.g. MIMIC-IV time-series)."""

    def __init__(self, X_sequences: Union[np.ndarray, list], y: Optional[Union[np.ndarray, pd.Series]] = None) -> None:
        """Initializes the dataset, converting inputs to torch tensors and handling padding.

        Args:
            X_sequences: Input sequential features of shape (n_patients, 48, n_features) or list of variable-length arrays.
            y: Optional target labels.
        """
        # Check if list of arrays or a 3D array
        if isinstance(X_sequences, list) or (isinstance(X_sequences, np.ndarray) and X_sequences.dtype == object):
            padded_seqs = []
            lengths = []
            for seq in X_sequences:
                seq_arr = np.array(seq, dtype=np.float32)
                # Cap sequence length at 48
                length = min(len(seq_arr), 48)
                lengths.append(length)
                
                padded = np.zeros((48, seq_arr.shape[1]), dtype=np.float32)
                padded[:length] = seq_arr[:length]
                padded_seqs.append(padded)
                
            self.X = torch.tensor(np.array(padded_seqs), dtype=torch.float32)
            self.lengths = torch.tensor(lengths, dtype=torch.long)
        else:
            X_arr = np.array(X_sequences, dtype=np.float32)
            self.X = torch.tensor(X_arr, dtype=torch.float32)
            
            # Determine lengths by finding the last timestep with non-zero features
            lengths = []
            for seq in X_arr:
                non_zero = np.any(seq != 0.0, axis=1)
                indices = np.where(non_zero)[0]
                if len(indices) > 0:
                    lengths.append(indices[-1] + 1)
                else:
                    lengths.append(1)
            self.lengths = torch.tensor(lengths, dtype=torch.long)

        if y is not None:
            self.y = torch.tensor(np.array(y), dtype=torch.long)
        else:
            self.y = None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


def get_data_loaders(
    X_train: Union[np.ndarray, pd.DataFrame],
    y_train: Optional[Union[np.ndarray, pd.Series]],
    X_val: Union[np.ndarray, pd.DataFrame],
    y_val: Optional[Union[np.ndarray, pd.Series]],
    X_test: Union[np.ndarray, pd.DataFrame],
    y_test: Optional[Union[np.ndarray, pd.Series]],
    batch_size: int = 256,
    num_workers: int = 2
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Generates PyTorch DataLoaders for train, validation, and test splits.

    Automatically detects whether the inputs are 3D sequences or 2D tabular features.

    Args:
        X_train: Training features.
        y_train: Training target labels.
        X_val: Validation features.
        y_val: Validation target labels.
        X_test: Test features.
        y_test: Test target labels.
        batch_size: Batch size for loaders.
        num_workers: Number of worker processes for data loading.

    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: Train, validation, and test loaders.
    """
    X_train_arr = np.array(X_train)
    
    # Auto-detect sequence datasets based on input dimension
    if X_train_arr.ndim == 3:
        train_dataset = SequenceDataset(X_train, y_train)
        val_dataset = SequenceDataset(X_val, y_val)
        test_dataset = SequenceDataset(X_test, y_test)
    else:
        train_dataset = ClinicalDataset(X_train, y_train)
        val_dataset = ClinicalDataset(X_val, y_val)
        test_dataset = ClinicalDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader

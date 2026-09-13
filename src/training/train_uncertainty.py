import os
from pathlib import Path
from typing import Any, Dict, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.uncertainty import MCDropoutEstimator
from src.utils.logger import get_logger

logger = get_logger()


def load_model_by_path(
    model_path: str,
    dataset_name: str,
    X_test: Any,
    y_test: Any
) -> nn.Module:
    """Helper to dynamically instantiate and load PyTorch state_dict for MLP, LSTM, or TabNet."""
    path_str = str(model_path).lower()
    
    # Determine classification target classes count
    # Kaggle dataset has 41 symptom-disease classes
    is_multiclass = "kaggle" in dataset_name.lower()
    n_classes = 41 if is_multiclass else 1

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if "mlp" in path_str:
        from src.models.mlp import ClinicalMLP
        n_features = X_test.shape[1]
        model = ClinicalMLP(n_features=n_features, n_classes=n_classes)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        return model
        
    elif "lstm" in path_str:
        from src.models.lstm_model import ClinicalLSTM
        # Sequence input expected shape (batch, steps, features)
        input_size = X_test.shape[2]
        model = ClinicalLSTM(input_size=input_size, hidden_size=128, num_layers=2, n_classes=n_classes)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        return model
        
    elif "tabnet" in path_str or model_path.endswith(".zip"):
        from src.models.tabnet_model import ClinicalTabNet
        # TabNetClassifier saves using custom framework save routine (.zip)
        wrapper = ClinicalTabNet.load(model_path)
        # Return internal network submodule
        return wrapper
        
    else:
        # Fallback load as MLP
        try:
            from src.models.mlp import ClinicalMLP
            n_features = X_test.shape[1]
            model = ClinicalMLP(n_features=n_features, n_classes=n_classes)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            return model
        except Exception as e:
            raise ValueError(f"Unsupported model type at path: {model_path}. Error: {e}")


def run_mc_dropout_analysis(
    dataset_name: str,
    model_path: str,
    X_test: Any,
    y_test: Any
) -> Dict[str, np.ndarray]:
    """Loads a trained model, performs Monte Carlo Dropout, evaluates uncertainty calibration, and saves results."""
    logger.info(f"Loading model from path {model_path} for MC Dropout analysis...")
    
    # Load model
    model = load_model_by_path(model_path, dataset_name, X_test, y_test)

    # Initialize MC Dropout Estimator
    estimator = MCDropoutEstimator(model=model, n_samples=50)

    # Run predictions with uncertainty quantification
    logger.info("Executing stochastic forward passes...")
    predictions_dict = estimator.predict_with_uncertainty(X_test)
    
    # Add y_true to predictions dictionary for export
    y_test_arr = np.array(y_test)
    predictions_dict["y_true"] = y_test_arr

    # Define plot saving directories
    dist_plot_path = f"data/processed/plots/{dataset_name}_uncertainty_distribution.png"
    calib_plot_path = f"data/processed/plots/{dataset_name}_uncertainty_calibration.png"

    # Generate and save distributions and calibration plots
    estimator.plot_uncertainty_distribution(predictions_dict, dataset_name, dist_plot_path)
    estimator.evaluate_uncertainty_calibration(predictions_dict, y_test_arr, calib_plot_path)

    # Calculate summary metrics
    std_prediction = predictions_dict["std_prediction"]
    mean_prediction = predictions_dict["mean_prediction"]

    # Retrieve hard predictions
    if mean_prediction.ndim > 1 and mean_prediction.shape[-1] > 1:
        preds = np.argmax(mean_prediction, axis=-1)
        correct = (preds == y_test_arr)
        # Sort std based on maximum prediction std
        std_eval = np.max(std_prediction, axis=-1)
    else:
        # Binary prediction (or 1D array)
        preds = (mean_prediction >= 0.5).astype(int)
        correct = (preds == y_test_arr)
        std_eval = std_prediction

    mean_unc = float(np.mean(std_eval))
    high_unc_mask = (std_eval >= 0.15)
    low_unc_mask = (std_eval < 0.05)

    n_high = int(np.sum(high_unc_mask))
    n_total = len(std_eval)
    pct_high = (n_high / n_total) * 100 if n_total > 0 else 0.0

    acc_low = float(np.mean(correct[low_unc_mask])) if np.sum(low_unc_mask) > 0 else 0.0
    acc_high = float(np.mean(correct[high_unc_mask])) if np.sum(high_unc_mask) > 0 else 0.0

    summary_str = (
        f"Mean uncertainty: {mean_unc:.3f} | "
        f"High-uncertainty samples: {n_high}/{n_total} ({pct_high:.1f}%) | "
        f"Accuracy on low-uncertainty: {acc_low:.2f} | "
        f"Accuracy on high-uncertainty: {acc_high:.2f}"
    )
    print(summary_str)
    logger.info(summary_str)

    # Export results dictionary to NPZ file
    save_dir = Path("data/processed/uncertainty")
    save_dir.mkdir(parents=True, exist_ok=True)
    npz_path = save_dir / f"{dataset_name}_mc_dropout_results.npz"
    
    np.savez(npz_path, **predictions_dict)
    logger.info(f"Saved uncertainty results database to {npz_path}")

    return predictions_dict

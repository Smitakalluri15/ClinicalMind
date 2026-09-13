import os
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn


class MCDropoutEstimator:
    """Estimates model predictive uncertainty using Monte Carlo (MC) Dropout."""

    def __init__(self, model: Union[nn.Module, Any], n_samples: int = 50) -> None:
        """Initializes the estimator.

        Args:
            model: PyTorch model or wrapper containing an underlying nn.Module.
            n_samples: Number of stochastic forward passes to run.
        """
        # Resolve underlying PyTorch module if a wrapper is provided
        if hasattr(model, "model") and hasattr(model.model, "network"):
            # TabNet wrapper
            self.model = model.model.network
        elif hasattr(model, "model") and isinstance(model.model, nn.Module):
            self.model = model.model
        else:
            self.model = model

        if not isinstance(self.model, nn.Module):
            raise TypeError("The model must be a PyTorch nn.Module or a wrapper enclosing one.")

        self.n_samples = n_samples

        # Check for dropout layer presence
        has_dropout = False
        for m in self.model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                has_dropout = True
                break
        
        is_tabnet = "tabnet" in self.model.__class__.__name__.lower()
        if not has_dropout and not is_tabnet:
            # Let's still allow it but print a warning
            import warnings
            warnings.warn("The model does not contain any standard nn.Dropout layers. Uncertainty estimations might be uniform.")

    @staticmethod
    def enable_dropout(model: nn.Module) -> None:
        """Iterates model.modules(), and for any nn.Dropout layer calls .train()

        while keeping the rest of the model in .eval() mode.
        """
        for m in model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.train()

    def predict_with_uncertainty(self, X: Union[torch.Tensor, np.ndarray]) -> Dict[str, np.ndarray]:
        """Runs stochastic forward passes and computes predictive uncertainty metrics.

        Args:
            X: Input features tensor or array of shape (n_samples, n_features) or (n_samples, seq_len, input_size).

        Returns:
            Dict containing mean prediction, standard deviation, predictive entropy,
            mutual information, and 95% confidence intervals.
        """
        self.model.eval()
        self.enable_dropout(self.model)

        # Convert input to torch.Tensor
        if not isinstance(X, torch.Tensor):
            X_tensor = torch.tensor(np.array(X), dtype=torch.float32)
        else:
            X_tensor = X.clone().detach()

        # Send to the model's device
        device = next(self.model.parameters()).device
        X_tensor = X_tensor.to(device)

        preds_list = []
        with torch.no_grad():
            for _ in range(self.n_samples):
                output = self.model(X_tensor)
                
                # Extract logits if output is a tuple (e.g. LSTM returns logits + attention)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output

                # Compute probabilities
                if logits.ndim > 1 and logits.shape[1] > 1:
                    probs = torch.softmax(logits, dim=-1)
                else:
                    probs = torch.sigmoid(logits)

                preds_list.append(probs.cpu().numpy())

        # Shape: (n_samples, n_data_points, n_classes) or (n_samples, n_data_points)
        preds_arr = np.stack(preds_list, axis=0)

        mean_prediction = np.mean(preds_arr, axis=0)
        std_prediction = np.std(preds_arr, axis=0)

        eps = 1e-12
        # Detect dimensions
        if mean_prediction.ndim == 1 or (mean_prediction.ndim == 2 and mean_prediction.shape[-1] == 1):
            # Binary classification
            p_pos = mean_prediction.squeeze(-1) if mean_prediction.ndim == 2 else mean_prediction
            p_neg = 1.0 - p_pos
            predictive_entropy = - (p_pos * np.log(p_pos + eps) + p_neg * np.log(p_neg + eps))

            # Sample entropy calculations
            p_all = preds_arr.squeeze(-1) if preds_arr.ndim == 3 else preds_arr
            sample_entropy = - (p_all * np.log(p_all + eps) + (1.0 - p_all) * np.log(1.0 - p_all + eps))
            mean_entropy = np.mean(sample_entropy, axis=0)
            mutual_information = predictive_entropy - mean_entropy

            # Restore squeezed dimensions for arrays
            if mean_prediction.ndim == 2:
                mean_prediction = mean_prediction.squeeze(-1)
                std_prediction = std_prediction.squeeze(-1)
        else:
            # Multiclass classification
            predictive_entropy = - np.sum(mean_prediction * np.log(mean_prediction + eps), axis=-1)
            sample_entropy = - np.sum(preds_arr * np.log(preds_arr + eps), axis=-1)
            mean_entropy = np.mean(sample_entropy, axis=0)
            mutual_information = predictive_entropy - mean_entropy

        # Confidence bounds calculation
        confidence_interval_95_low = np.clip(mean_prediction - 1.96 * std_prediction, 0.0, 1.0)
        confidence_interval_95_high = np.clip(mean_prediction + 1.96 * std_prediction, 0.0, 1.0)
        confidence_interval_95 = np.stack([confidence_interval_95_low, confidence_interval_95_high], axis=-1)

        return {
            "mean_prediction": mean_prediction,
            "std_prediction": std_prediction,
            "predictive_entropy": predictive_entropy,
            "mutual_information": mutual_information,
            "confidence_interval_95": confidence_interval_95,
            "predictions_all": preds_arr
        }

    def classify_uncertainty_level(
        self,
        std_prediction: np.ndarray,
        thresholds: Tuple[float, float] = (0.05, 0.15)
    ) -> List[str]:
        """Categorizes prediction standard deviation values into clinical tiers."""
        low_thresh, high_thresh = thresholds
        levels = []
        for val in std_prediction:
            if isinstance(val, np.ndarray):
                std_val = float(np.max(val))
            else:
                std_val = float(val)

            if std_val < low_thresh:
                levels.append("low")
            elif std_val < high_thresh:
                levels.append("medium")
            else:
                levels.append("high")
        return levels

    def plot_uncertainty_distribution(
        self,
        predictions_dict: Dict[str, Any],
        dataset_name: str,
        save_path: str,
        y_true: Optional[np.ndarray] = None
    ) -> None:
        """Plots distribution of uncertainty stds and a mean vs std scatter plot."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        mean_pred = predictions_dict["mean_prediction"]
        std_pred = predictions_dict["std_prediction"]
        if y_true is None:
            y_true = predictions_dict.get("y_true")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 1. Histogram of stds
        sns.histplot(std_pred, kde=True, ax=axes[0], color="teal")
        axes[0].set_title(f"{dataset_name} - Uncertainty Distribution")
        axes[0].set_xlabel("Predictive Standard Deviation (std)")
        axes[0].set_ylabel("Frequency Count")

        # 2. Scatter: Mean vs Std
        if y_true is not None:
            # Flatten or handle multi-class predictions by taking positive class
            m_plot = mean_pred[:, 1] if (mean_pred.ndim == 2 and mean_pred.shape[1] > 1) else mean_pred
            s_plot = np.max(std_pred, axis=-1) if std_pred.ndim == 2 else std_pred
            scatter = axes[1].scatter(m_plot, s_plot, c=y_true, cmap="coolwarm", alpha=0.6, edgecolors="none")
            legend = axes[1].legend(*scatter.legend_elements(), title="Actual Label")
            axes[1].add_artist(legend)
        else:
            m_plot = mean_pred[:, 1] if (mean_pred.ndim == 2 and mean_pred.shape[1] > 1) else mean_pred
            s_plot = np.max(std_pred, axis=-1) if std_pred.ndim == 2 else std_pred
            axes[1].scatter(m_plot, s_plot, color="teal", alpha=0.6, edgecolors="none")

        axes[1].set_title(f"{dataset_name} - Predictions vs Uncertainty")
        axes[1].set_xlabel("Mean Predicted Probability")
        axes[1].set_ylabel("Predictive Standard Deviation")
        axes[1].axvline(0.5, color="red", linestyle="--", alpha=0.7, label="Boundary (0.5)")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved uncertainty distribution plot: {save_path}")

    def evaluate_uncertainty_calibration(
        self,
        predictions_dict: Dict[str, Any],
        y_true: np.ndarray,
        save_path: str
    ) -> None:
        """Plots calibration accuracy across sorted uncertainty deciles."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mean_pred = predictions_dict["mean_prediction"]
        std_pred = predictions_dict["std_prediction"]
        y_true = np.array(y_true)

        if mean_pred.ndim > 1 and mean_pred.shape[1] > 1:
            preds = np.argmax(mean_pred, axis=-1)
            correct = (preds == y_true)
            # Multiclass std is multi-dimensional; use max class std for sorting
            std_sort = np.max(std_pred, axis=-1)
        else:
            preds = (mean_pred >= 0.5).astype(int)
            correct = (preds == y_true)
            std_sort = std_pred

        # Sort indices by uncertainty
        sorted_idx = np.argsort(std_sort)
        sorted_correct = correct[sorted_idx]
        sorted_std = std_sort[sorted_idx]

        n_samples = len(sorted_idx)
        bin_size = max(1, n_samples // 10)

        bin_accs = []
        for i in range(10):
            start = i * bin_size
            end = min(n_samples, (i + 1) * bin_size) if i == 9 else (i + 1) * bin_size
            if start >= n_samples:
                break
            bin_accs.append(float(np.mean(sorted_correct[start:end])))

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(7, 5))
        plt.plot(range(1, len(bin_accs) + 1), bin_accs, marker="o", color="crimson", linewidth=2)
        plt.title("Uncertainty Calibration (Accuracy vs Uncertainty Decile)")
        plt.xlabel("Uncertainty Deciles (1 = Lowest, 10 = Highest)")
        plt.ylabel("Accuracy Score")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.xticks(range(1, len(bin_accs) + 1))
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved uncertainty calibration plot: {save_path}")

import torch
import torch.nn as nn
from typing import List

class ClinicalMLP(nn.Module):
    """Feedforward neural network for tabular clinical datasets.

    Architecture:
      Input -> Linear(n_features, 512) -> BatchNorm1d(512) -> ReLU -> Dropout(0.3)
      -> Linear(512, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.2)
      -> Linear(256, 128) -> BatchNorm1d(128) -> ReLU -> Dropout(0.1)
      -> Linear(128, n_classes)
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 1,
        hidden_dims: List[int] = [512, 256, 128],
        dropout_rates: List[float] = [0.3, 0.2, 0.1]
    ) -> None:
        """Initializes the MLP layers dynamically.

        Args:
            n_features: Number of input features.
            n_classes: Number of output target classes. Default is 1 for binary.
            hidden_dims: List of dimensions for hidden layers.
            dropout_rates: List of dropout probabilities for hidden layers.
        """
        super().__init__()
        
        if len(hidden_dims) != len(dropout_rates):
            raise ValueError("hidden_dims and dropout_rates lists must have the same length.")

        layers = []
        in_dim = n_features
        for i, out_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.BatchNorm1d(out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rates[i]))
            in_dim = out_dim

        self.features = nn.Sequential(*layers)
        self.output_layer = nn.Linear(in_dim, n_classes)

        # Apply weight initialization
        self._init_weights()

    def _init_weights(self) -> None:
        """Initializes layer weights using Kaiming normal and BatchNorm defaults."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the network.

        Args:
            x: Input feature tensor of shape (batch_size, n_features).

        Returns:
            torch.Tensor: Output logits.
        """
        x_features = self.features(x)
        return self.output_layer(x_features)

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts representations from the second-to-last hidden layer.

        Used for model stacking and ensemble steps.

        Args:
            x: Input feature tensor of shape (batch_size, n_features).

        Returns:
            torch.Tensor: High-level activations of shape (batch_size, 128).
        """
        self.eval()
        with torch.no_grad():
            return self.features(x)

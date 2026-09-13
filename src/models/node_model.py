import torch
import torch.nn as nn
from typing import List, Tuple, Union

class Sparsemax(nn.Module):
    """An implementation of sparsemax activation in PyTorch."""

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Translate input by max for numerical stability
        input = input - torch.max(input, dim=self.dim, keepdim=True).values
        
        # Sort input in descending order
        sorted_input, _ = torch.sort(input, descending=True, dim=self.dim)
        
        # Compute threshold function
        cumsum = torch.cumsum(sorted_input, dim=self.dim)
        k = torch.arange(1, sorted_input.size(self.dim) + 1, device=input.device).float()
        
        # Broadcast k to match cumulative sums
        k_shape = [1] * input.ndim
        k_shape[self.dim] = -1
        k = k.view(k_shape)
        
        # Determine supports
        support = (1 + k * sorted_input) > cumsum
        
        # Find index threshold where support is True
        support_count = torch.sum(support.long(), dim=self.dim, keepdim=True)
        
        # Gather sum of supports
        cumsum_gathered = torch.gather(cumsum, dim=self.dim, index=support_count - 1)
        tau = (cumsum_gathered - 1.0) / support_count.float()
        
        # Apply projection
        return torch.clamp(input - tau, min=0.0)


class ObliviousDecisionTree(nn.Module):
    """Vectorized differentiable oblivious decision trees."""

    def __init__(
        self,
        n_features: int,
        depth: int = 6,
        n_trees: int = 1024,
        n_outputs: int = 1
    ) -> None:
        """Initializes the oblivious decision trees parameter weights.

        Args:
            n_features: Input dimensionality.
            depth: Tree depth (number of splits per tree).
            n_trees: Total number of trees in this vectorized module.
            n_outputs: Weight output dimensions per tree.
        """
        super().__init__()
        self.n_features = n_features
        self.depth = depth
        self.n_trees = n_trees
        self.n_outputs = n_outputs

        # Learnable split thresholds: shape (n_trees, depth)
        self.feature_thresholds = nn.Parameter(torch.randn(n_trees, depth))

        # Learnable feature selectors: shape (n_trees, depth, n_features)
        self.feature_selectors = nn.Parameter(torch.randn(n_trees, depth, n_features))

        # Learnable leaf weights: shape (n_trees, 2**depth, n_outputs)
        self.leaf_weights = nn.Parameter(torch.randn(n_trees, 2**depth, n_outputs))

        self.sparsemax = Sparsemax(dim=-1)

        # Precompute binary decision indices: shape (2**depth, depth)
        indices = torch.arange(2**depth)
        binary_matrix = []
        for i in range(depth):
            bit = (indices >> i) & 1
            binary_matrix.append(bit)
        
        self.register_buffer("indices_tensor", torch.stack(binary_matrix, dim=-1).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes outputs of n_trees oblivious trees in a vectorized manner.

        Args:
            x: Input feature tensor of shape (batch_size, n_features).

        Returns:
            torch.Tensor: Vectorized tree outputs of shape (batch_size, n_trees, n_outputs).
        """
        # Feature selectors projection: shape (n_trees, depth, n_features)
        selectors_weights = self.sparsemax(self.feature_selectors)

        # Select features: shape (batch_size, n_trees, depth)
        x_selected = torch.einsum("bi,tdi->btd", x, selectors_weights)

        # Soft comparison to thresholds (sigmoid scaling: temp=0.1)
        # shape: (batch_size, n_trees, depth)
        c = torch.sigmoid((x_selected - self.feature_thresholds) / 0.1)

        # Calculate path probabilities: c vs indices_tensor bits
        # shape: (batch_size, n_trees, 1, depth)
        c_expanded = c.unsqueeze(2)
        # shape: (1, 1, 2**depth, depth)
        indices_expanded = self.indices_tensor.view(1, 1, 2**self.depth, self.depth)

        # path_probs: (batch_size, n_trees, 2**depth, depth)
        path_probs = c_expanded * indices_expanded + (1.0 - c_expanded) * (1.0 - indices_expanded)

        # leaf_probs: (batch_size, n_trees, 2**depth)
        leaf_probs = torch.prod(path_probs, dim=-1)

        # Apply weights: shape (batch_size, n_trees, n_outputs)
        outputs = torch.einsum("btl,tlo->bto", leaf_probs, self.leaf_weights)
        
        return outputs


class NODELayer(nn.Module):
    """NODELayer stacking oblivious decision trees with residual features connection."""

    def __init__(self, n_features: int, n_trees: int = 1024, depth: int = 6) -> None:
        """Initializes the stacked oblivious trees.

        Args:
            n_features: Number of features.
            n_trees: Number of trees.
            depth: Tree depth.
        """
        super().__init__()
        # Each tree outputs n_features values to allow direct residual sum
        self.trees = ObliviousDecisionTree(
            n_features=n_features,
            depth=depth,
            n_trees=n_trees,
            n_outputs=n_features
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs NODELayer computation.

        Args:
            x: Input feature tensor of shape (batch_size, n_features).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Layer residual output, and raw tree outputs.
        """
        # shape: (batch_size, n_trees, n_features)
        tree_outputs = self.trees(x)
        
        # Mean across all tree ensembles: shape (batch_size, n_features)
        mean_output = torch.mean(tree_outputs, dim=1)
        
        # Add residual input features
        layer_output = mean_output + x
        
        return layer_output, tree_outputs


class ClinicalNODE(nn.Module):
    """Neural Oblivious Decision Ensembles (NODE) classifier model."""

    def __init__(
        self,
        n_features: int,
        n_classes: int = 1,
        n_layers: int = 2,
        n_trees: int = 1024,
        depth: int = 6
    ) -> None:
        """Initializes ClinicalNODE architecture.

        Args:
            n_features: Number of input features.
            n_classes: Number of target classes (1 for binary).
            n_layers: Stack layers depth.
            n_trees: Number of oblivious trees per layer.
            depth: Splits depth.
        """
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.n_trees = n_trees
        self.depth = depth

        # Stack n_layers NODELayers
        self.layers = nn.ModuleList([
            NODELayer(n_features, n_trees=n_trees, depth=depth)
            for _ in range(n_layers)
        ])
        
        # Final Linear head: shape (n_trees * n_layers) -> n_classes
        self.head = nn.Linear(n_trees * n_layers, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through NODE layers and linear classification head.

        Args:
            x: Input feature tensor.

        Returns:
            torch.Tensor: Output logits.
        """
        layer_input = x
        all_tree_outputs = []

        for layer in self.layers:
            layer_output, tree_outputs = layer(layer_input)
            
            # shape: (batch_size, n_trees)
            tree_scalars = torch.mean(tree_outputs, dim=2)
            all_tree_outputs.append(tree_scalars)
            
            layer_input = layer_output

        # Concatenate outputs from all decision trees across all layers
        # shape: (batch_size, n_trees * n_layers)
        concat_outputs = torch.cat(all_tree_outputs, dim=1)
        
        return self.head(concat_outputs)

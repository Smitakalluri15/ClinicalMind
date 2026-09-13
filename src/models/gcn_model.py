import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Any, Dict, Union
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

class ClinicalGCN(nn.Module):
    """Graph Convolutional Network (GCN) for disease node classification on heterogeneous clinical graphs."""

    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int = 128,
        n_classes: int = 41,
        n_layers: int = 3,
        dropout: float = 0.5
    ) -> None:
        """Initializes GCN layers, batch normalization, and classification head.

        Args:
            node_feature_dim: Dimension of input node features.
            hidden_dim: Representation dimension size for middle layers.
            n_classes: Number of disease classification target categories.
            n_layers: Total GCNConv layers stacked.
            dropout: Probability rate of dropout regularization.
        """
        super().__init__()
        self.conv1 = GCNConv(node_feature_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
        self.conv3 = GCNConv(hidden_dim, hidden_dim // 2)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 2)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(hidden_dim // 2, n_classes)

    def forward(self, data: Data, return_embeddings: bool = False):
        """Runs GCN forward pass over full graph, returning logits for disease nodes only.

        Args:
            data: PyTorch Geometric Data object with .x, .edge_index, and .edge_attr.
            return_embeddings: If True, also returns the disease node embedding representations.

        Returns:
            torch.Tensor or Tuple[torch.Tensor, torch.Tensor]:
                - logits of shape (41, 41) representing disease predictions.
                - disease embeddings of shape (41, hidden_dim // 2) if return_embeddings is True.
        """
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr
        
        # Layer 1
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Layer 3
        x = self.conv3(x, edge_index, edge_weight=edge_weight)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Extract disease node embeddings (indices 131 to 171, where node_type == 1)
        disease_mask = (data.node_type == 1)
        h_disease = x[disease_mask]
        
        # Classification head applied to disease nodes
        logits = self.classifier(h_disease)
        
        if return_embeddings:
            return logits, h_disease
        return logits


class PatientInferenceWrapper:
    """Wrapper to run single patient GCN inference based on active symptom vector queries."""

    @staticmethod
    def predict_disease(
        patient_symptom_vector: np.ndarray,
        graph_data: Data,
        model: nn.Module,
        label_names: List[str]
    ) -> List[Tuple[str, float]]:
        """Predicts the top 5 disease classes and their associated probabilities.

        Args:
            patient_symptom_vector: Binary array of shape (131,) where 1 means active symptom.
            graph_data: Base PyG Data object of the heterogeneous symptom-disease graph.
            model: Trained ClinicalGCN model.
            label_names: List of disease class string names.

        Returns:
            List[Tuple[str, float]]: Sorted list of top 5 (disease_name, probability) tuples.
        """
        model.eval()
        device = next(model.parameters()).device
        
        with torch.no_grad():
            # Clone and transfer graph structure to model device
            data = graph_data.clone().to(device)
            
            # Map query symptoms vector to float tensor activations
            symptom_tensor = torch.tensor(patient_symptom_vector, dtype=torch.float32, device=device)
            
            # Update graph node features: scale symptom feature diagonals by active symptom activations
            data.x = data.x.clone()
            n_symptoms = len(patient_symptom_vector)
            data.x[:n_symptoms] = data.x[:n_symptoms] * symptom_tensor.unsqueeze(1)
            
            # Model forward execution
            logits = model(data) # shape (41, 41)
            
            # Extract self-prediction logits on the diagonal of (n_diseases, n_classes)
            diag_logits = torch.diagonal(logits) # shape (41,)
            
            # Compute probabilities over categories
            probs = torch.softmax(diag_logits, dim=0).cpu().numpy()
            
            # Sort in descending order of confidence and extract top 5
            top_indices = np.argsort(probs)[::-1][:5]
            
            predictions = []
            for idx in top_indices:
                predictions.append((label_names[idx], float(probs[idx])))
                
            return predictions

    @staticmethod
    def predict_with_ensemble(
        patient_features: Any,
        level0_fitted_models: Dict[str, Any],
        ensemble_model: Any
    ) -> Tuple[Union[float, np.ndarray], Dict[str, Union[float, np.ndarray]]]:
        """Runs single-patient prediction using a stacking ensemble of level-0 models.

        Args:
            patient_features: Input features for level-0 models.
                              Tabular: shape (1, n_features).
                              Sequence (MIMIC): shape (1, 48, 6).
            level0_fitted_models: Dict mapping level-0 model names to their fitted instances.
            ensemble_model: Fitted ClinicalStackingEnsemble model instance.

        Returns:
            Tuple[Union[float, np.ndarray], Dict[str, Union[float, np.ndarray]]]:
                - final_probability: Stacking ensemble's predicted probability
                - level0_predictions: Individual predictions from each level-0 model
        """
        import torch
        import pandas as pd
        import numpy as np
        
        level0_predictions = {}
        row_values = []
        
        for model_name in ensemble_model.level0_model_names:
            model = level0_fitted_models[model_name]
            
            # 1. PyTorch inference (e.g. ClinicalLSTM)
            if isinstance(model, torch.nn.Module):
                model.eval()
                device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
                model.to(device)
                
                with torch.no_grad():
                    if not isinstance(patient_features, torch.Tensor):
                        x_tensor = torch.tensor(patient_features, dtype=torch.float32, device=device)
                    else:
                        x_tensor = patient_features.to(device).float()
                        
                    if x_tensor.ndim == 2 and hasattr(model, "input_size") and model.input_size == x_tensor.shape[1]:
                        x_tensor = x_tensor.unsqueeze(0)
                        
                    outputs = model(x_tensor)
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                    else:
                        logits = outputs
                        
                    if logits.ndim == 2 and logits.shape[1] == 1:
                        pred_prob = torch.sigmoid(logits).item()
                    elif logits.ndim == 2 and logits.shape[1] == 2:
                        pred_prob = torch.softmax(logits, dim=1)[:, 1].item()
                    elif logits.ndim == 2 and logits.shape[1] > 2:
                        pred_prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    else:
                        pred_prob = torch.sigmoid(logits).item()
            
            # 2. Classical / Wrapper models (e.g. ClinicalXGBoost, ClinicalTabNet)
            else:
                feat_input = np.asarray(patient_features)
                if feat_input.ndim == 3:
                    feat_input = feat_input.reshape(feat_input.shape[0], -1)
                
                if hasattr(model, "feature_names") and model.feature_names is not None and feat_input.shape[1] == len(model.feature_names):
                    X_df = pd.DataFrame(feat_input, columns=model.feature_names)
                else:
                    X_df = feat_input
                    
                probs = model.predict_proba(X_df)
                
                if probs.ndim == 2 and probs.shape[1] > 1:
                    if probs.shape[1] == 2:
                        pred_prob = float(probs[0, 1])
                    else:
                        pred_prob = probs[0]
                else:
                    pred_prob = float(probs[0])
                    
            level0_predictions[model_name] = pred_prob
            row_values.append(pred_prob)
            
        df_row = pd.DataFrame([row_values], columns=ensemble_model.level0_model_names)
        ensemble_probs = ensemble_model.predict_proba(df_row)
        
        if ensemble_probs.ndim == 2 and ensemble_probs.shape[1] > 1:
            if ensemble_probs.shape[1] == 2:
                final_probability = float(ensemble_probs[0, 1])
            else:
                final_probability = ensemble_probs[0]
        else:
            final_probability = float(ensemble_probs[0])
            
        return final_probability, level0_predictions

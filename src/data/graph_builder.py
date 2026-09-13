import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from typing import List, Tuple, Union, Dict, Optional
from torch_geometric.data import Data
from src.utils.logger import get_logger

logger = get_logger()

class GraphBuilder:
    """Builder for constructing heterogeneous clinical knowledge graphs from binary symptom-disease matrices."""

    def __init__(self) -> None:
        pass

    def build_symptom_cooccurrence_matrix(
        self, X_binary: np.ndarray, feature_names: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes symptom-symptom Jaccard co-occurrence edges.

        Args:
            X_binary: Binary indicators of symptoms of shape (n_patients, n_symptoms).
            feature_names: List of symptom feature names.

        Returns:
            Tuple containing:
                - edge_index (torch.Tensor): Undirected edge index tensor of shape (2, n_edges)
                - edge_weight (torch.Tensor): Edge weight tensor of shape (n_edges,)
        """
        n_symptoms = X_binary.shape[1]
        logger.info(f"Computing symptom co-occurrence matrix for {n_symptoms} features...")
        
        # C[i, j] = Count of patients who have BOTH symptom i and symptom j
        C = np.dot(X_binary.T, X_binary)
        diag = np.diagonal(C)
        
        # Jaccard similarity: C[i, j] / (C[i, i] + C[j, j] - C[i, j])
        diag_sum = diag[:, None] + diag[None, :]
        denom = diag_sum - C
        denom = np.where(denom == 0, 1e-9, denom)  # Avoid division by zero
        J = C / denom
        
        src_nodes = []
        dst_nodes = []
        weights = []
        
        # Extract undirected edges exceeding Jaccard threshold of 0.05
        # Exclude self-loops (i != j)
        for i in range(n_symptoms):
            for j in range(n_symptoms):
                if i != j and J[i, j] > 0.05:
                    src_nodes.append(i)
                    dst_nodes.append(j)
                    weights.append(J[i, j])
                    
        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        
        logger.info(f"Found {edge_index.shape[1]} symptom-symptom co-occurrence edges.")
        return edge_index, edge_weight

    def build_symptom_disease_edges(
        self, X_binary: np.ndarray, y_encoded: np.ndarray, feature_names: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes symptom-disease directed edges based on conditional probabilities.

        Args:
            X_binary: Binary indicators of symptoms of shape (n_patients, n_symptoms).
            y_encoded: Encoded disease class labels of shape (n_patients,).
            feature_names: List of symptom feature names.

        Returns:
            Tuple containing:
                - edge_index (torch.Tensor): Directed edge index tensor of shape (2, n_edges)
                - edge_weight (torch.Tensor): Edge weight tensor of shape (n_edges,)
        """
        n_symptoms = X_binary.shape[1]
        n_diseases = len(np.unique(y_encoded))
        logger.info(f"Computing symptom-disease association edges for {n_diseases} classes...")
        
        src_nodes = []
        dst_nodes = []
        weights = []
        
        for d in range(n_diseases):
            disease_mask = (y_encoded == d)
            n_disease_patients = np.sum(disease_mask)
            if n_disease_patients == 0:
                continue
                
            # Subset symptom rows for patients with disease d
            sub_X = X_binary[disease_mask]
            
            # P(symptom_i | disease_d) = mean of symptom indicators
            probs = np.mean(sub_X, axis=0)
            
            for i in range(n_symptoms):
                p = float(probs[i])
                if p > 0.3:
                    # Directed edge from symptom_i (0 to 130) to disease_d (131 to 171)
                    src_nodes.append(i)
                    dst_nodes.append(n_symptoms + d)
                    weights.append(p)
                    
        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        
        logger.info(f"Found {edge_index.shape[1]} symptom-disease directed association edges.")
        return edge_index, edge_weight

    def build_full_graph(
        self,
        X_binary: Union[np.ndarray, pd.DataFrame],
        y_encoded: Union[np.ndarray, pd.Series],
        feature_names: List[str],
        label_names: List[str]
    ) -> Data:
        """Constructs a complete heterogeneous graph Data object containing symptoms and diseases.

        Saves the resulting .pt object to data/processed/graphs/symptom_disease_graph.pt.

        Args:
            X_binary: Binary symptom matrix.
            y_encoded: Encoded class labels.
            feature_names: List of symptom strings.
            label_names: List of disease class strings.

        Returns:
            Data: PyTorch Geometric Data object representing the heterogeneous graph.
        """
        X_arr = np.array(X_binary, dtype=np.float32)
        y_arr = np.array(y_encoded, dtype=np.int64)
        
        n_symptoms = X_arr.shape[1]
        n_diseases = len(label_names)
        total_nodes = n_symptoms + n_diseases
        
        # 1. Compute node features
        # Symptom features: Prevalence rate in dataset on the diagonal
        prevalences = np.mean(X_arr, axis=0)
        x_symptom = np.diag(prevalences) # shape (131, 131)
        
        # Disease features: Identity one-hot matrix of shape (41, 41) padded to size (41, 131)
        x_disease_identity = np.eye(n_diseases)
        x_disease = np.zeros((n_diseases, n_symptoms), dtype=np.float32)
        x_disease[:, :n_diseases] = x_disease_identity
        
        # Concatenate features
        node_features = np.concatenate([x_symptom, x_disease], axis=0)
        x_tensor = torch.tensor(node_features, dtype=torch.float32)
        
        # 2. Build edges
        edge_index_cooc, edge_weight_cooc = self.build_symptom_cooccurrence_matrix(X_arr, feature_names)
        edge_index_assoc, edge_weight_assoc = self.build_symptom_disease_edges(X_arr, y_arr, feature_names)
        
        edge_index = torch.cat([edge_index_cooc, edge_index_assoc], dim=1)
        edge_weight = torch.cat([edge_weight_cooc, edge_weight_assoc], dim=0)
        
        # 3. Build Node Labels & Node Types
        # Symptom nodes get label -1, disease nodes get class index d
        y_labels = torch.full((total_nodes,), -1, dtype=torch.long)
        y_labels[n_symptoms:] = torch.arange(n_diseases, dtype=torch.long)
        
        # Node types: 0 = symptom, 1 = disease
        node_type = torch.zeros(total_nodes, dtype=torch.long)
        node_type[n_symptoms:] = 1
        
        # Assemble GNN Data object
        graph_data = Data(
            x=x_tensor,
            edge_index=edge_index,
            edge_attr=edge_weight,
            y=y_labels,
            node_type=node_type
        )
        
        # Save graph object
        graph_dir = Path("data/processed/graphs")
        graph_dir.mkdir(parents=True, exist_ok=True)
        graph_path = graph_dir / "symptom_disease_graph.pt"
        torch.save(graph_data, graph_path)
        logger.info(f"Saved PyTorch Geometric graph object to: {graph_path}")
        
        return graph_data

    def visualize_graph(
        self,
        data: Data,
        feature_names: List[str],
        label_names: List[str],
        top_k: int = 20,
        save_path: Optional[str] = None
    ) -> None:
        """Visualizes the top-k most connected symptom nodes and their connected diseases.

        Args:
            data: PyTorch Geometric Data object containing full graph.
            feature_names: List of symptom names.
            label_names: List of disease class names.
            top_k: Number of symptom nodes to include based on highest degree.
            save_path: File path to save the generated PNG plot.
        """
        n_symptoms = len(feature_names)
        edges = data.edge_index.numpy()
        edge_weights = data.edge_attr.numpy()
        
        # Calculate degrees of nodes
        degrees = np.zeros(data.num_nodes, dtype=int)
        for idx in range(edges.shape[1]):
            degrees[edges[0, idx]] += 1
            degrees[edges[1, idx]] += 1
            
        # Select top k symptom nodes with the highest degree
        symptom_degrees = degrees[:n_symptoms]
        top_symptoms = np.argsort(symptom_degrees)[::-1][:top_k]
        top_symptoms_set = set(top_symptoms)
        
        # Find disease nodes connected to these top symptoms
        connected_diseases = set()
        for idx in range(edges.shape[1]):
            u, v = edges[0, idx], edges[1, idx]
            if u in top_symptoms_set and v >= n_symptoms:
                connected_diseases.add(v)
            elif v in top_symptoms_set and u >= n_symptoms:
                connected_diseases.add(u)
                
        connected_diseases_list = list(connected_diseases)
        node_set = top_symptoms_set.union(connected_diseases)
        
        # Construct networkx visualization graph
        G = nx.Graph()
        for s in top_symptoms:
            G.add_node(s, label=feature_names[s], type="symptom")
        for d in connected_diseases_list:
            G.add_node(d, label=label_names[d - n_symptoms], type="disease")
            
        # Add edges entirely within the selected subgraph
        for idx in range(edges.shape[1]):
            u, v = edges[0, idx], edges[1, idx]
            if u in node_set and v in node_set:
                if not G.has_edge(u, v):
                    G.add_edge(u, v, weight=float(edge_weights[idx]))
                    
        # Node drawing configurations
        symptom_color = "#3498db" # Neon blue
        disease_color = "#e74c3c" # Crimson red
        
        colors = []
        labels = {}
        for n in G.nodes():
            labels[n] = G.nodes[n]["label"]
            if G.nodes[n]["type"] == "symptom":
                colors.append(symptom_color)
            else:
                colors.append(disease_color)
                
        # Compute layout
        plt.figure(figsize=(16, 12))
        pos = nx.spring_layout(G, k=0.35, iterations=50, seed=42)
        
        # Draw edges with width proportional to weight
        weights = [G[u][v]["weight"] * 3 for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.3, edge_color="gray")
        
        # Draw nodes with distinct colors and sizing
        node_sizes = [600 if G.nodes[n]["type"] == "symptom" else 1000 for n in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=node_sizes, alpha=0.9, edgecolors="black")
        
        # Draw labels with clear visibility
        nx.draw_networkx_labels(
            G, pos, labels, 
            font_size=10, 
            font_weight="bold", 
            font_color="#2c3e50"
        )
        
        plt.title(
            f"Kaggle Symptom-Disease Knowledge Graph (Top {top_k} Symptoms & Associated Diseases)", 
            fontsize=16, 
            fontweight="bold", 
            pad=20
        )
        plt.axis("off")
        
        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved graph visualization image to: {save_path}")
            
        plt.close()

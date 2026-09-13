import os
import pytest
import numpy as np
import torch
from pathlib import Path
from torch_geometric.data import Data

from src.data.graph_builder import GraphBuilder


def test_graph_builder_matrices():
    builder = GraphBuilder()
    
    # 5 symptoms, 10 patients
    X_binary = np.array([
        [1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0]
    ])
    feature_names = ["S1", "S2", "S3", "S4", "S5"]
    
    edge_index, edge_weight = builder.build_symptom_cooccurrence_matrix(X_binary, feature_names)
    
    # Assert return types and dimensions
    assert isinstance(edge_index, torch.Tensor)
    assert isinstance(edge_weight, torch.Tensor)
    assert edge_index.ndim == 2
    assert edge_index.shape[0] == 2
    assert len(edge_weight) == edge_index.shape[1]
    
    # Jaccard similarities:
    # S1 and S2 co-occur in rows 0, 1, 8 (3 times). S1 appears 4 times, S2 appears 3 times.
    # Jaccard = 3 / (4 + 3 - 3) = 3 / 4 = 0.75 > 0.05 (should be present as edges)
    # Check if edge between 0 and 1 is present
    found_edge = False
    for col in range(edge_index.shape[1]):
        u, v = edge_index[0, col].item(), edge_index[1, col].item()
        if u == 0 and v == 1:
            found_edge = True
            assert pytest.approx(edge_weight[col].item(), 0.01) == 0.75
    assert found_edge


def test_graph_builder_symptom_disease_associations():
    builder = GraphBuilder()
    
    X_binary = np.array([
        [1, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 1]
    ])
    y_encoded = np.array([0, 0, 1, 1])
    feature_names = ["S1", "S2", "S3"]
    
    edge_index, edge_weight = builder.build_symptom_disease_edges(X_binary, y_encoded, feature_names)
    
    # Disease 0 has 2 patients, S1 occurs in both, so P(S1|D0) = 1.0 > 0.3 (should have edge)
    # S2 occurs in 0, so P(S2|D0) = 0.0 <= 0.3 (no edge)
    # Disease 1 has 2 patients, S2 occurs in both, so P(S2|D1) = 1.0 > 0.3 (should have edge)
    # S3 occurs in 1, so P(S3|D1) = 0.5 > 0.3 (should have edge)
    
    # Edges should be: (S1 -> D0) -> (0 -> 3), (S2 -> D1) -> (1 -> 4), (S3 -> D1) -> (2 -> 4)
    edges = set()
    for col in range(edge_index.shape[1]):
        u, v = edge_index[0, col].item(), edge_index[1, col].item()
        edges.add((u, v))
        if u == 0 and v == 3:
            assert pytest.approx(edge_weight[col].item(), 0.01) == 1.0
        if u == 2 and v == 4:
            assert pytest.approx(edge_weight[col].item(), 0.01) == 0.5
            
    assert (0, 3) in edges
    assert (1, 4) in edges
    assert (2, 4) in edges
    assert (0, 4) not in edges


def test_build_full_graph_and_visualize(tmp_path):
    builder = GraphBuilder()
    
    # Mock symptoms and disease classes
    X_binary = np.random.choice([0, 1], p=[0.7, 0.3], size=(100, 15))
    y_encoded = np.random.randint(0, 3, size=(100,))
    feature_names = [f"Sym_{i}" for i in range(15)]
    label_names = ["Disease_A", "Disease_B", "Disease_C"]
    
    graph_data = builder.build_full_graph(X_binary, y_encoded, feature_names, label_names)
    
    # Total nodes = 15 symptoms + 3 diseases = 18 nodes
    assert isinstance(graph_data, Data)
    assert graph_data.num_nodes == 18
    assert graph_data.x.shape == (18, 15)  # 18 nodes, 15 symptom features
    
    # Check node types: first 15 are 0 (symptom), last 3 are 1 (disease)
    assert torch.equal(graph_data.node_type[:15], torch.zeros(15, dtype=torch.long))
    assert torch.equal(graph_data.node_type[15:], torch.ones(3, dtype=torch.long))
    
    # Check labels
    assert torch.equal(graph_data.y[:15], torch.full((15,), -1, dtype=torch.long))
    assert torch.equal(graph_data.y[15:], torch.tensor([0, 1, 2], dtype=torch.long))

    # Test visualization exporting
    png_path = tmp_path / "graph.png"
    builder.visualize_graph(graph_data, feature_names, label_names, top_k=5, save_path=str(png_path))
    assert png_path.exists()
    assert png_path.stat().st_size > 0
    
    # Test PyG graph object saved
    pt_path = Path("data/processed/graphs/symptom_disease_graph.pt")
    assert pt_path.exists()
    assert pt_path.stat().st_size > 0

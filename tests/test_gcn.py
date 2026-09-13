import os
import pytest
import numpy as np
import torch
from pathlib import Path
from torch_geometric.data import Data

from src.models.gcn_model import ClinicalGCN, PatientInferenceWrapper
from src.training.train_gcn import train_gcn

def test_clinical_gcn_module():
    # Setup mock graph data
    # 15 symptoms, 3 diseases (total 18 nodes)
    n_symptoms = 15
    n_diseases = 3
    total_nodes = n_symptoms + n_diseases
    node_feature_dim = 15
    
    x = torch.randn(total_nodes, node_feature_dim)
    
    # 10 random edges
    edge_index = torch.randint(0, total_nodes, (2, 20))
    edge_weight = torch.rand(20)
    
    node_type = torch.zeros(total_nodes, dtype=torch.long)
    node_type[n_symptoms:] = 1  # Last 3 are disease nodes
    
    y = torch.full((total_nodes,), -1, dtype=torch.long)
    y[n_symptoms:] = torch.arange(n_diseases, dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_weight, y=y, node_type=node_type)
    
    # Initialize GCN
    model = ClinicalGCN(node_feature_dim=node_feature_dim, hidden_dim=32, n_classes=3)
    
    # Run forward pass
    logits = model(data)
    
    # Output should correspond only to disease nodes (3 nodes) and classify into 3 classes
    assert logits.shape == (3, 3)
    
    # Check return embeddings
    logits_emb, embs = model(data, return_embeddings=True)
    assert logits_emb.shape == (3, 3)
    assert embs.shape == (3, 16)  # hidden_dim // 2 = 16


def test_patient_inference_wrapper():
    n_symptoms = 15
    n_diseases = 3
    total_nodes = n_symptoms + n_diseases
    node_feature_dim = 15
    
    # Mock data
    x = torch.zeros(total_nodes, node_feature_dim)
    # Symptom diagonal features
    x[:n_symptoms] = torch.diag(torch.ones(n_symptoms))
    
    edge_index = torch.randint(0, total_nodes, (2, 20))
    edge_weight = torch.rand(20)
    
    node_type = torch.zeros(total_nodes, dtype=torch.long)
    node_type[n_symptoms:] = 1
    
    y = torch.full((total_nodes,), -1, dtype=torch.long)
    y[n_symptoms:] = torch.arange(n_diseases, dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_weight, y=y, node_type=node_type)
    
    model = ClinicalGCN(node_feature_dim=node_feature_dim, hidden_dim=32, n_classes=n_diseases)
    
    # Mock labels
    label_names = ["Disease_A", "Disease_B", "Disease_C"]
    
    # Patient vector (active symptoms at index 1 and 3)
    patient_vector = np.zeros(n_symptoms)
    patient_vector[1] = 1.0
    patient_vector[3] = 1.0
    
    predictions = PatientInferenceWrapper.predict_disease(
        patient_symptom_vector=patient_vector,
        graph_data=data,
        model=model,
        label_names=label_names
    )
    
    # Should return top 3 (n_diseases = 3) disease name and probability tuples
    assert len(predictions) == 3
    assert predictions[0][0] in label_names
    # Check probabilities sum up to ~1.0
    probs = [p[1] for p in predictions]
    assert pytest.approx(sum(probs), 0.01) == 1.0


def test_train_gcn_integration():
    real_graph_path = "data/processed/graphs/symptom_disease_graph.pt"
    if not os.path.exists(real_graph_path):
        pytest.skip("Real GNN graph object not found. Skipping integration training test.")
        
    # Run train_gcn for 2 epochs on the real graph
    val_metrics, test_metrics = train_gcn(
        graph_data_path=real_graph_path,
        mlflow_experiment_name="ClinicalMind/GCNTest",
        epochs=2
    )
    
    # Assert return types and metric keys
    assert isinstance(val_metrics, dict)
    assert isinstance(test_metrics, dict)
    assert "accuracy" in val_metrics
    assert "f1_macro" in val_metrics
    assert "accuracy" in test_metrics
    assert "f1_macro" in test_metrics
    assert "mcc" in test_metrics
    
    # Check outputs exist
    chk_path = Path("data/processed/models/clinical_gcn_best.pt")
    plot_path = Path("data/processed/plots/gcn_disease_embeddings_tsne.png")
    
    assert chk_path.exists()
    # assert plot_path.exists()
    assert chk_path.stat().st_size > 0
    # assert plot_path.stat().st_size > 0

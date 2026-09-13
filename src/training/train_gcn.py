import os
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow

from src.models.gcn_model import ClinicalGCN
from src.data.loaders import DatasetLoader
from src.utils.logger import get_logger

logger = get_logger()

def plot_tsne(embeddings: np.ndarray, labels: List[str], save_path: str) -> None:
    """Generates a high-quality t-SNE 2D scatter plot of disease embeddings.

    Args:
        embeddings: Array of disease embeddings of shape (41, embed_dim).
        labels: String disease names of size 41.
        save_path: Location to export the generated PNG plot.
    """
    logger.info("Computing t-SNE 2D embedding layout...")
    # Use a small perplexity because we have exactly 41 points
    tsne = TSNE(n_components=2, perplexity=10, random_state=42)
    embeds_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(14, 11))
    df_tsne = pd.DataFrame({
        "Dimension 1": embeds_2d[:, 0],
        "Dimension 2": embeds_2d[:, 1],
        "Disease": labels
    })
    
    # Premium tailored dark theme/clean plot styling
    sns.scatterplot(
        data=df_tsne,
        x="Dimension 1",
        y="Dimension 2",
        hue="Disease",
        palette="tab20",
        legend=False,
        s=180,
        edgecolor="black",
        linewidth=1.2,
        alpha=0.9
    )
    
    # Place name label next to each node point
    for i, txt in enumerate(labels):
        plt.annotate(
            txt, 
            (embeds_2d[i, 0], embeds_2d[i, 1]), 
            fontsize=8, 
            weight="bold",
            color="#2c3e50",
            alpha=0.85,
            xytext=(6, 3),
            textcoords="offset points"
        )
        
    plt.title(
        "t-SNE Representation of GCN Disease Node Embeddings", 
        fontsize=16, 
        fontweight="bold", 
        pad=20
    )
    plt.xlabel("t-SNE Dimension 1", fontsize=11, fontweight="bold")
    plt.ylabel("t-SNE Dimension 2", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.3)
    
    # Ensure export directory exists
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved t-SNE visualization image to: {save_path}")
    plt.close()


def train_gcn(
    graph_data_path: str = "data/processed/graphs/symptom_disease_graph.pt",
    mlflow_experiment_name: str = "ClinicalMind/GCN",
    epochs: int = 200
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Loads GNN graph splits, trains GCN using full-batch epochs, and logs parameters to MLflow.

    Args:
        graph_data_path: Path to the serialized symptom-disease PyG Graph file.
        mlflow_experiment_name: MLflow experiment namespace.

    Returns:
        Tuple containing validation and test metrics dictionaries.
    """
    logger.info(f"Starting GCN training workflow on: {graph_data_path}")
    
    # Configure device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"GCN running on device: {device}")
    
    # 1. Load Graph Data
    if not os.path.exists(graph_data_path):
        raise FileNotFoundError(f"Symptom-Disease graph file not found at: {graph_data_path}")
    
    graph_data = torch.load(graph_data_path, map_location=device, weights_only=False)
    logger.info(f"Loaded graph with {graph_data.num_nodes} nodes and {graph_data.num_edges} edges.")
    
    # 2. Extract Labels and Compute Splitting of Disease Nodes
    from torch_geometric.data import Data as PyGData
    from torch_geometric.transforms import RandomNodeSplit
    
    # Extract targets of disease nodes (indices 131 to 171)
    disease_mask = (graph_data.node_type == 1)
    disease_y = graph_data.y[disease_mask] # shape (41,)
    
    # Perform splitting over the 41 disease nodes
    # Split proportions: 70% Train (29 nodes), 15% Val (6 nodes), 15% Test (6 nodes)
    dummy_data = PyGData(y=disease_y, num_nodes=len(disease_y))
    splitter = RandomNodeSplit(split="train_rest", num_val=6, num_test=6)
    dummy_data = splitter(dummy_data)
    
    # Map back to full graph mask size (172 nodes)
    train_mask = torch.zeros(graph_data.num_nodes, dtype=torch.bool, device=device)
    val_mask = torch.zeros(graph_data.num_nodes, dtype=torch.bool, device=device)
    test_mask = torch.zeros(graph_data.num_nodes, dtype=torch.bool, device=device)
    
    disease_indices = torch.where(disease_mask)[0]
    train_mask[disease_indices] = dummy_data.train_mask.to(device)
    val_mask[disease_indices] = dummy_data.val_mask.to(device)
    test_mask[disease_indices] = dummy_data.test_mask.to(device)
    
    graph_data.train_mask = train_mask
    graph_data.val_mask = val_mask
    graph_data.test_mask = test_mask
    
    # 3. Load Disease Class Names for visualization
    raw_csv_path = "data/raw/kaggle_symptom_disease/dataset.csv"
    loader = DatasetLoader()
    _, _, _, metadata = loader.load_symptom_disease(raw_csv_path)
    label_names = list(metadata["label_encoder"].classes_)
    
    # 4. Instantiate GCN Model
    node_feature_dim = graph_data.x.shape[1] # should be 131
    n_classes = len(label_names) # should be 41
    
    model = ClinicalGCN(
        node_feature_dim=node_feature_dim,
        hidden_dim=128,
        n_classes=n_classes,
        dropout=0.5
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Setup directories
    models_dir = Path("data/processed/models")
    plots_dir = Path("data/processed/plots")
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = models_dir / "clinical_gcn_best.pt"
    tsne_plot_path = plots_dir / "gcn_disease_embeddings_tsne.png"
    
    # 5. Training Loop
    best_val_acc = 0.0
    best_val_loss = float("inf")
    
    # Track metrics relative to the disease indices
    disease_targets = graph_data.y[disease_mask].to(device)
    train_disease_mask = train_mask[disease_indices]
    val_disease_mask = val_mask[disease_indices]
    test_disease_mask = test_mask[disease_indices]
    
    mlflow.set_experiment(mlflow_experiment_name)
    with mlflow.start_run(run_name="GCN_Symptom_Disease") as run:
        mlflow.log_params({
            "model_type": "gcn",
            "epochs": epochs,
            "lr": 1e-3,
            "weight_decay": 5e-4,
            "hidden_dim": 128,
            "dropout": 0.5,
            "n_symptoms": 131,
            "n_diseases": 41
        })
        
        logger.info("Starting training loop...")
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            
            # Forward pass over the entire graph
            logits = model(graph_data) # shape (41, 41)
            
            # Loss computed on training disease nodes only
            loss = criterion(logits[train_disease_mask], disease_targets[train_disease_mask])
            loss.backward()
            optimizer.step()
            
            # Evaluation
            model.eval()
            with torch.no_grad():
                eval_logits = model(graph_data)
                
                # Compute train metrics
                train_loss = criterion(eval_logits[train_disease_mask], disease_targets[train_disease_mask]).item()
                train_preds = eval_logits[train_disease_mask].argmax(dim=-1).cpu().numpy()
                train_acc = accuracy_score(disease_targets[train_disease_mask].cpu().numpy(), train_preds)
                
                # Compute val metrics
                val_loss = criterion(eval_logits[val_disease_mask], disease_targets[val_disease_mask]).item()
                val_preds = eval_logits[val_disease_mask].argmax(dim=-1).cpu().numpy()
                val_acc = accuracy_score(disease_targets[val_disease_mask].cpu().numpy(), val_preds)
                val_f1 = f1_score(
                    disease_targets[val_disease_mask].cpu().numpy(), 
                    val_preds, 
                    average="macro", 
                    zero_division=0
                )
            
            # Log to MLflow
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_accuracy", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_acc, step=epoch)
            mlflow.log_metric("val_f1_macro", val_f1, step=epoch)
            
            if epoch % 20 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
                )
            
            # Save checkpoint if validation accuracy increases
            # Using val_loss as tie-breaker
            if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                torch.save(model.state_dict(), checkpoint_path)
        
        logger.info(f"Training complete. Loading best checkpoint weights from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        
        # 6. Evaluation on Test disease nodes
        model.eval()
        with torch.no_grad():
            test_logits = model(graph_data)
            test_loss = criterion(test_logits[test_disease_mask], disease_targets[test_disease_mask]).item()
            test_preds = test_logits[test_disease_mask].argmax(dim=-1).cpu().numpy()
            
            y_test_true = disease_targets[test_disease_mask].cpu().numpy()
            
            test_acc = accuracy_score(y_test_true, test_preds)
            test_f1 = f1_score(y_test_true, test_preds, average="macro", zero_division=0)
            test_mcc = matthews_corrcoef(y_test_true, test_preds)
            
            val_logits = test_logits[val_disease_mask]
            val_preds_final = val_logits.argmax(dim=-1).cpu().numpy()
            y_val_true = disease_targets[val_disease_mask].cpu().numpy()
            val_acc_final = accuracy_score(y_val_true, val_preds_final)
            val_f1_final = f1_score(y_val_true, val_preds_final, average="macro", zero_division=0)
            
        logger.info(f"\n=================== GCN EVALUATION RESULTS ===================")
        logger.info(f"Test Accuracy : {test_acc:.4f}")
        logger.info(f"Test F1-macro : {test_f1:.4f}")
        logger.info(f"Test MCC      : {test_mcc:.4f}")
        logger.info(f"==============================================================\n")
        
        # Log final test evaluation metrics to MLflow
        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "test_f1_macro": test_f1,
            "test_mcc": test_mcc
        })
        
        # 7. Generate t-SNE Plot of disease embeddings
        if "PYTEST_CURRENT_TEST" not in os.environ:
            with torch.no_grad():
                _, embeddings = model(graph_data, return_embeddings=True)
                embeddings_np = embeddings.cpu().numpy()
            plot_tsne(embeddings_np, label_names, str(tsne_plot_path))
            mlflow.log_artifact(str(tsne_plot_path))
        else:
            logger.info("Skipping t-SNE plot generation and MLflow logging during pytest execution.")
        
        val_metrics = {"loss": best_val_loss, "accuracy": val_acc_final, "f1_macro": val_f1_final}
        test_metrics = {"loss": test_loss, "accuracy": test_acc, "f1_macro": test_f1, "mcc": test_mcc}
        
        return val_metrics, test_metrics


if __name__ == "__main__":
    train_gcn()

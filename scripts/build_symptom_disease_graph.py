import os
import sys
from pathlib import Path

# Adjust python path to handle imports seamlessly
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.loaders import DatasetLoader
from src.data.graph_builder import GraphBuilder
from src.utils.logger import get_logger

logger = get_logger()

def main():
    logger.info("Starting symptom-disease knowledge graph construction pipeline...")
    
    # Paths
    dataset_path = project_root / "data" / "raw" / "kaggle_symptom_disease" / "dataset.csv"
    graph_pt_path = project_root / "data" / "processed" / "graphs" / "symptom_disease_graph.pt"
    graph_png_path = project_root / "data" / "processed" / "graphs" / "symptom_disease_graph.png"
    
    if not dataset_path.exists():
        logger.error(f"Kaggle Symptom-Disease dataset not found at {dataset_path}")
        sys.exit(1)
        
    # Initialize components
    loader = DatasetLoader()
    builder = GraphBuilder()
    
    # Load dataset
    logger.info("Loading Kaggle Symptom-Disease dataset...")
    X, y, feature_names, metadata = loader.load_symptom_disease(str(dataset_path))
    
    # Class label names mapping (from LabelEncoder)
    le = metadata["label_encoder"]
    label_names = list(le.classes_)
    
    # Build and serialize GNN data object
    logger.info("Building full heterogeneous clinical knowledge graph...")
    graph_data = builder.build_full_graph(X, y, feature_names, label_names)
    
    # Save visualization
    logger.info("Generating and saving NetworkX visualization...")
    builder.visualize_graph(
        data=graph_data,
        feature_names=feature_names,
        label_names=label_names,
        top_k=20,
        save_path=str(graph_png_path)
    )
    
    logger.info("Pipeline completed successfully.")
    logger.info(f"Serialized Graph Data path: {graph_pt_path}")
    logger.info(f"Graph Visualization path: {graph_png_path}")

if __name__ == "__main__":
    main()

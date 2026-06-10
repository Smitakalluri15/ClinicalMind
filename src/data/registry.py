import sys
from pathlib import Path
from typing import List, Optional, Dict

# Ensure project root is in python path to handle config imports seamlessly
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import DatasetConfig, load_datasets_config

class DatasetRegistry:
    """Registry class to centralize access to ClinicalMind dataset configurations."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        """Initializes the registry by loading configurations from datasets.yaml.

        Args:
            config_path: Optional Path to the datasets.yaml file. If not provided,
                         it defaults to config/datasets.yaml relative to the config.py directory.
        """
        configs = load_datasets_config(config_path)
        self._datasets: Dict[str, DatasetConfig] = {cfg.name: cfg for cfg in configs}

    def get_dataset(self, name: str) -> DatasetConfig:
        """Retrieves a typed DatasetConfig object for a given dataset name.

        Args:
            name: The name of the dataset.

        Returns:
            DatasetConfig: The typed configuration object.

        Raises:
            KeyError: If the dataset name is not registered.
        """
        if name not in self._datasets:
            raise KeyError(
                f"Dataset '{name}' is not registered. "
                f"Available datasets: {self.list_datasets()}"
            )
        return self._datasets[name]

    def list_datasets(self) -> List[str]:
        """Returns a list of all registered dataset names.

        Returns:
            List[str]: List of dataset names.
        """
        return list(self._datasets.keys())

    def get_task_type(self, name: str) -> str:
        """Retrieves the machine learning task type for a dataset by name.

        Args:
            name: The name of the dataset.

        Returns:
            str: The task type of the dataset (e.g., 'binary', 'multiclass').

        Raises:
            KeyError: If the dataset name is not registered.
        """
        dataset = self.get_dataset(name)
        return dataset.task_type


if __name__ == "__main__":
    print("=== ClinicalMind Dataset Registry Demo ===")
    
    # Initialize the registry (loads config/datasets.yaml by default)
    registry = DatasetRegistry()
    
    # 1. Test list_datasets()
    available_datasets = registry.list_datasets()
    print(f"Registered Datasets: {available_datasets}\n")
    
    # 2. Test get_dataset() and get_task_type()
    for ds_name in available_datasets:
        config = registry.get_dataset(ds_name)
        task_type = registry.get_task_type(ds_name)
        
        print(f"Dataset: {config.name}")
        print(f"  Task Type: {task_type}")
        print(f"  Source URL: {config.source_url}")
        print(f"  Local Path: {config.local_path}")
        print(f"  Rows/Features: {config.n_rows} rows, {config.n_features} features")
        print(f"  Target Column: {config.target_column}")
        print(f"  Positive Class Ratio: {config.positive_class_ratio}")
        print(f"  Requires Credentials: {config.requires_credentials}")
        print(f"  Description: {config.description}")
        print("-" * 50)

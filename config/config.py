import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
import yaml

@dataclass(frozen=True)
class DatasetConfig:
    """A dataclass representing a dataset's configuration parameters."""
    name: str
    source_url: str
    local_path: str
    n_rows: Optional[int]
    n_features: Optional[int]
    target_column: Optional[str]
    task_type: str
    positive_class_ratio: Optional[float]
    requires_credentials: bool
    description: str


def load_datasets_config(config_path: Optional[Path] = None) -> List[DatasetConfig]:
    """Loads dataset configurations from datasets.yaml using PyYAML.

    Args:
        config_path: Optional path to datasets.yaml. Defaults to config/datasets.yaml relative to this script.

    Returns:
        List[DatasetConfig]: A list of typed DatasetConfig objects.

    Raises:
        FileNotFoundError: If datasets.yaml cannot be located.
        ValueError: If the file is empty or missing the 'datasets' key.
    """
    if config_path is None:
        # Locate datasets.yaml relative to the current directory of config.py
        current_dir = Path(__file__).resolve().parent
        config_path = current_dir / "datasets.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Dataset configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    if not config_data or "datasets" not in config_data:
        raise ValueError("Malformed datasets.yaml: must contain a 'datasets' root key.")

    return [DatasetConfig(**dataset_raw) for dataset_raw in config_data["datasets"]]

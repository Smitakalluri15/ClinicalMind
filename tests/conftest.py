import os
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

@pytest.fixture(scope="session")
def pima_data():
    from src.data.loaders import DatasetLoader
    loader = DatasetLoader()
    X, y, features, meta = loader.load_pima_diabetes(str(DATA_DIR / "pima_indians_diabetes" / "diabetes.csv"))
    return X, y, features, meta

@pytest.fixture(scope="session")
def uci_data():
    from src.data.loaders import DatasetLoader
    loader = DatasetLoader()
    X, y, features, meta = loader.load_uci_heart_disease(str(DATA_DIR / "uci_heart_disease" / "processed.cleveland.data"))
    return X, y, features, meta

@pytest.fixture(scope="session")
def framingham_data():
    from src.data.loaders import DatasetLoader
    loader = DatasetLoader()
    X, y, features, meta = loader.load_framingham(str(DATA_DIR / "framingham_heart_study" / "framingham.csv"))
    return X, y, features, meta

import os
import shutil
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.tabnet_model import ClinicalTabNet
from src.training.train_tabnet import train_tabnet

def test_clinical_tabnet_wrapper_lifecycle(tmp_path):
    # Setup dummy data
    X = pd.DataFrame(np.random.randn(50, 10), columns=[f"feat_{i}" for i in range(10)])
    y = np.random.randint(0, 2, size=(50,))

    # 1. Initialize
    model = ClinicalTabNet(n_features=10, n_classes=2, task="binary")
    assert model.n_features == 10
    assert model.n_classes == 2
    assert model.task == "binary"

    # 2. Fit
    model.fit(X, y, max_epochs=2, batch_size=16)
    assert model.is_trained

    # 3. Predict & Predict Proba
    preds = model.predict(X)
    assert preds.shape == (50,)
    
    probs = model.predict_proba(X)
    assert probs.shape == (50, 2)

    # 4. Feature importances
    fi = model.get_feature_importances()
    assert isinstance(fi, pd.Series)
    assert len(fi) == 10
    assert list(fi.index) == [f"feat_{i}" for i in range(10)]

    # 5. Attention Masks shape
    masks = model.get_attention_masks(X)
    # n_steps is fixed to 5
    assert masks.shape == (5, 50, 10)

    # 6. Save & Load
    save_path = tmp_path / "tabnet_test_model"
    model.save(str(save_path))
    
    # Check that model zip file was created
    assert Path(str(save_path) + ".zip").exists()

    loaded_model = ClinicalTabNet.load(str(save_path))
    assert loaded_model.is_trained
    assert loaded_model.n_features == 10
    assert loaded_model.n_classes == 2
    assert loaded_model.task == "binary"
    
    # Validate predictions match
    loaded_preds = loaded_model.predict(X)
    assert (preds == loaded_preds).all()


def test_train_tabnet_runner(tmp_path):
    # Setup dummy train/val/test splits
    X_train = pd.DataFrame(np.random.randn(80, 8), columns=[f"feat_{i}" for i in range(8)])
    y_train = pd.Series(np.random.randint(0, 2, size=(80,)))
    X_val = pd.DataFrame(np.random.randn(20, 8), columns=[f"feat_{i}" for i in range(8)])
    y_val = pd.Series(np.random.randint(0, 2, size=(20,)))
    X_test = pd.DataFrame(np.random.randn(20, 8), columns=[f"feat_{i}" for i in range(8)])
    y_test = pd.Series(np.random.randint(0, 2, size=(20,)))

    # Run train_tabnet
    val_metrics, test_metrics = train_tabnet(
        dataset_name="test_temp_tabnet",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="ClinicalMind/TestTabNet"
    )

    assert "auc" in val_metrics
    assert "auc" in test_metrics

    # Verify artifacts exist
    chk_path = Path("data/processed/models/test_temp_tabnet_tabnet/model.zip")
    plt_path = Path("data/processed/plots/test_temp_tabnet_tabnet_attention.png")
    
    assert chk_path.exists()
    assert plt_path.exists()

    # Clean up local generated files
    if chk_path.parent.exists():
        shutil.rmtree(chk_path.parent)
    if plt_path.exists():
        os.remove(plt_path)

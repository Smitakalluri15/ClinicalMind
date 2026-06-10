import os
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.data.sampler import ClinicalSampler


@pytest.fixture
def dummy_binary_data():
    # 80 majority samples (class 0), 20 minority samples (class 1)
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 4), columns=["col1", "col2", "col3", "col4"])
    y = pd.Series([0] * 80 + [1] * 20, name="target")
    return X, y


@pytest.fixture
def dummy_multiclass_data():
    # 40 class 0, 40 class 1, 20 class 2
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 4), columns=["col1", "col2", "col3", "col4"])
    y = pd.Series([0] * 40 + [1] * 40 + [2] * 20, name="target")
    return X, y


def test_sampler_init():
    # Test valid initialization
    sampler = ClinicalSampler(strategy="smote", random_state=123, sampling_ratio=0.4)
    assert sampler.strategy == "smote"
    assert sampler.random_state == 123
    assert sampler.sampling_ratio == 0.4

    # Test invalid strategy raises ValueError
    with pytest.raises(ValueError) as excinfo:
        ClinicalSampler(strategy="invalid_strat")
    assert "Invalid strategy" in str(excinfo.value)


def test_fit_resample_none(dummy_binary_data):
    X, y = dummy_binary_data
    sampler = ClinicalSampler(strategy="none")
    X_res, y_res = sampler.fit_resample(X, y)
    assert X_res.shape == X.shape
    assert y_res.shape == y.shape
    assert X_res.equals(X)
    assert y_res.equals(y)


def test_fit_resample_binary_strategies(dummy_binary_data):
    X, y = dummy_binary_data
    
    # 1. SMOTE
    sampler = ClinicalSampler(strategy="smote", sampling_ratio=0.5, random_state=42)
    X_res, y_res = sampler.fit_resample(X, y)
    # Target ratio 0.5 means N_minority_after / (N_minority_after + N_majority) = 0.5
    # So N_minority_after = N_majority = 80. Total should be 160.
    assert X_res.shape == (160, 4)
    assert y_res.shape == (160,)
    assert (y_res == 1).sum() == 80
    assert (y_res == 0).sum() == 80

    # 2. BorderlineSMOTE
    sampler_b = ClinicalSampler(strategy="borderline_smote", sampling_ratio=0.5, random_state=42)
    X_res_b, y_res_b = sampler_b.fit_resample(X, y)
    assert X_res_b.shape == (160, 4)
    assert (y_res_b == 1).sum() == 80

    # 3. ADASYN
    sampler_a = ClinicalSampler(strategy="adasyn", sampling_ratio=0.5, random_state=42)
    X_res_a, y_res_a = sampler_a.fit_resample(X, y)
    # ADASYN might generate a slightly different count than exactly 80 due to its heuristic, but it should be close
    assert abs(X_res_a.shape[0] - 160) <= 5
    assert (y_res_a == 1).sum() > 20

    # 4. Combined (SMOTE + Tomek Links)
    sampler_c = ClinicalSampler(strategy="combined", sampling_ratio=0.5, random_state=42)
    X_res_c, y_res_c = sampler_c.fit_resample(X, y)
    # Combined should be less than 160 because Tomek Links removes overlapping samples
    assert X_res_c.shape[0] < 160
    assert (y_res_c == 1).sum() > 20


def test_fit_resample_multiclass_skips(dummy_multiclass_data):
    X, y = dummy_multiclass_data
    sampler = ClinicalSampler(strategy="smote")
    X_res, y_res = sampler.fit_resample(X, y)
    assert X_res.shape == X.shape
    assert y_res.shape == y.shape
    assert X_res.equals(X)
    assert y_res.equals(y)


def test_create_splits(dummy_binary_data):
    X, y = dummy_binary_data
    sampler = ClinicalSampler(strategy="smote", sampling_ratio=0.5, random_state=42)

    X_train, X_val, X_test, y_train, y_val, y_test = sampler.create_splits(
        X, y, test_size=0.15, val_size=0.15, random_state=42
    )

    # Original size is 100
    # Test size = 15
    # Val size = 16 (due to stratification rounding)
    # Train size (before resampling) = 69 (majority = 55, minority = 14)
    # Train size (after resampling to 50/50 ratio) = 55 majority + 55 minority = 110
    assert X_test.shape == (15, 4)
    assert X_val.shape == (16, 4)
    assert X_train.shape == (110, 4)

    # Class distributions in val/test must be stratified (approx 80/20)
    assert (y_test == 0).sum() in [11, 12, 13]
    assert (y_val == 0).sum() in [12, 13, 14]

    # Train class distribution should be fully balanced (55/55)
    assert (y_train == 0).sum() == 55
    assert (y_train == 1).sum() == 55


def test_save_splits(tmp_path, dummy_binary_data):
    X, y = dummy_binary_data
    sampler = ClinicalSampler(strategy="smote", sampling_ratio=0.5, random_state=42)

    splits = sampler.create_splits(X, y, test_size=0.15, val_size=0.15, random_state=42)
    output_dir = tmp_path / "splits_out"

    sampler.save_splits(splits, dataset_name="test_pima", output_dir=str(output_dir))

    # Verify npy files exist
    assert (output_dir / "test_pima_X_train.npy").exists()
    assert (output_dir / "test_pima_X_val.npy").exists()
    assert (output_dir / "test_pima_X_test.npy").exists()
    assert (output_dir / "test_pima_y_train.npy").exists()
    assert (output_dir / "test_pima_y_val.npy").exists()
    assert (output_dir / "test_pima_y_test.npy").exists()

    # Load arrays and verify values
    X_train_loaded = np.load(output_dir / "test_pima_X_train.npy")
    assert X_train_loaded.shape == splits[0].shape

    # Verify metadata JSON exists and contents match
    metadata_file = output_dir / "test_pima_splits_metadata.json"
    assert metadata_file.exists()

    with open(metadata_file, "r") as f:
        meta = json.load(f)

    assert meta["dataset_name"] == "test_pima"
    assert meta["resampling_strategy_used"] == "smote"
    assert meta["splits"]["train"]["n_samples"] == splits[0].shape[0]
    assert meta["splits"]["val"]["n_samples"] == splits[1].shape[0]
    assert meta["splits"]["test"]["n_samples"] == splits[2].shape[0]
    assert meta["features"] == ["col1", "col2", "col3", "col4"]


def test_compare_strategies(dummy_binary_data):
    X, y = dummy_binary_data
    sampler = ClinicalSampler(strategy="smote")
    df_comp = sampler.compare_strategies(X, y)

    assert isinstance(df_comp, pd.DataFrame)
    assert list(df_comp.columns) == [
        "strategy",
        "n_samples_after",
        "minority_ratio_after",
        "time_elapsed_seconds"
    ]
    assert len(df_comp) == 5
    assert set(df_comp["strategy"]) == {
        "smote",
        "borderline_smote",
        "adasyn",
        "combined",
        "none"
    }


def test_plot_resampling(tmp_path, dummy_binary_data):
    X, y = dummy_binary_data
    sampler = ClinicalSampler(strategy="smote")
    X_res, y_res = sampler.fit_resample(X, y)

    plot_path = tmp_path / "resampling_plot.png"
    sampler.plot_resampling(y, y_res, dataset_name="test_pima", save_path=str(plot_path))

    assert plot_path.exists()
    assert plot_path.stat().st_size > 0

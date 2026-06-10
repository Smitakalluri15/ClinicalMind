import os
import json
import pytest
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

from src.data.pipeline import PreprocessingPipeline, run_all_datasets


@pytest.fixture
def dummy_pima_data():
    # Mock data with missing values to test imputer + features for feature engineering
    data = {
        'Pregnancies': [2, 6, 0, 1],
        'Glucose': [120.0, np.nan, 90.0, 150.0],
        'BloodPressure': [80.0, 70.0, np.nan, 90.0],
        'SkinThickness': [20.0, 30.0, 25.0, np.nan],
        'Insulin': [100.0, np.nan, 150.0, np.nan],
        'BMI': [25.0, 30.0, 28.5, np.nan],
        'DiabetesPedigreeFunction': [0.5, 0.3, 0.4, 0.8],
        'Age': [30, 40, 25, 35]
    }
    X = pd.DataFrame(data)
    y = pd.Series([0, 1, 0, 1], name="Outcome")
    return X, y


def test_pipeline_build_and_fit_transform(dummy_pima_data):
    X, y = dummy_pima_data
    
    pipeline = PreprocessingPipeline(dataset_name="pima_indians_diabetes")
    pipe_obj = pipeline.build()

    # Verify steps
    assert "imputer" in pipe_obj.named_steps
    assert "engineer" in pipe_obj.named_steps
    assert "scaler" in pipe_obj.named_steps

    # Fit transform and report
    output_dir = "temp_pipeline_out"
    X_trans, y_trans = pipeline.fit_transform_and_report(X, y, "pima_indians_diabetes", output_dir)

    assert X_trans.shape[0] == 4
    assert X_trans.isnull().sum().sum() == 0
    assert y_trans.equals(y)

    # Check report contents
    assert pipeline.report_ is not None
    assert pipeline.report_["dataset_name"] == "pima_indians_diabetes"
    assert pipeline.report_["before_shape"] == [4, 8]
    assert "imputation_stats" in pipeline.report_
    assert "engineered_feature_names" in pipeline.report_
    assert "scaling_stats" in pipeline.report_


def test_pipeline_serialization(tmp_path, dummy_pima_data):
    X, y = dummy_pima_data
    
    pipeline = PreprocessingPipeline(dataset_name="pima_indians_diabetes")
    pipeline.build()
    
    output_dir = tmp_path / "pipeline_report"
    X_trans, _ = pipeline.fit_transform_and_report(X, y, "pima_indians_diabetes", str(output_dir))

    save_path = tmp_path / "pima_pipeline.joblib"
    pipeline.save(str(save_path))

    # Verify save files exist
    assert save_path.exists()
    assert save_path.with_suffix(".json").exists()

    # Load fitted pipeline
    loaded_pipeline = PreprocessingPipeline.load(str(save_path))
    assert loaded_pipeline.dataset_name == "pima_indians_diabetes"
    assert loaded_pipeline.pipeline_ is not None
    assert loaded_pipeline.report_ is not None

    # Verify prediction/transformation matches
    X_trans_loaded = loaded_pipeline.pipeline_.transform(X)
    assert X_trans.equals(X_trans_loaded)


def test_run_all_datasets(tmp_path):
    # Create mock directory tree for all 4 datasets
    data_dir = tmp_path / "raw_data"
    data_dir.mkdir()

    # 1. UCI Heart
    uci_dir = data_dir / "uci_heart_disease"
    uci_dir.mkdir()
    uci_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
    # Generate age > 0 to avoid division by zero in chol_age_ratio
    df_uci = pd.DataFrame(np.random.randint(1, 10, size=(10, 14)), columns=uci_cols)
    df_uci["age"] = np.random.randint(30, 80, size=10)
    df_uci.to_csv(uci_dir / "heart.csv", index=False)

    # 2. PIMA
    pima_dir = data_dir / "pima_indians_diabetes"
    pima_dir.mkdir()
    pima_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df_pima = pd.DataFrame(np.random.randint(1, 10, size=(10, 9)), columns=pima_cols)
    df_pima["Age"] = np.random.randint(20, 80, size=10)
    df_pima.to_csv(pima_dir / "pima.csv", index=False)

    # 3. Framingham
    framingham_dir = data_dir / "framingham_heart_study"
    framingham_dir.mkdir()
    framingham_cols = ['male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose', 'TenYearCHD']
    df_fram = pd.DataFrame(np.random.randint(1, 10, size=(10, 16)), columns=framingham_cols)
    df_fram["age"] = np.random.randint(30, 80, size=10)
    df_fram.to_csv(framingham_dir / "framingham.csv", index=False)

    # 4. Kaggle Symptom-Disease
    symptom_dir = data_dir / "kaggle_symptom_disease"
    symptom_dir.mkdir()
    symptom_cols = ['symptom1', 'symptom2', 'prognosis']
    pd.DataFrame([
        [1, 0, 'Fungal infection'],
        [0, 1, 'Allergy'],
        [1, 1, 'Fungal infection'],
        [0, 0, 'Allergy']
    ], columns=symptom_cols).to_csv(symptom_dir / "dataset.csv", index=False)

    output_dir = tmp_path / "processed_data"

    # Run
    run_all_datasets(str(data_dir), str(output_dir))

    # Verify pipelines exist
    assert (output_dir / "pipelines" / "uci_heart_disease_pipeline.joblib").exists()
    assert (output_dir / "pipelines" / "pima_indians_diabetes_pipeline.joblib").exists()
    assert (output_dir / "pipelines" / "framingham_heart_study_pipeline.joblib").exists()
    assert (output_dir / "pipelines" / "kaggle_symptom_disease_pipeline.joblib").exists()

    # Verify consolidated preprocessing report JSON exists
    assert (output_dir / "reports" / "preprocessing_report.json").exists()

    with open(output_dir / "reports" / "preprocessing_report.json", "r") as f:
        reports = json.load(f)

    assert "uci_heart_disease" in reports
    assert "pima_indians_diabetes" in reports


def test_pipeline_smoke_load_fitted_pipelines():
    output_dir = Path("data/processed")
    pipelines_dir = output_dir / "pipelines"
    
    datasets = ["pima_indians_diabetes", "uci_heart_disease", "framingham_heart_study", "kaggle_symptom_disease"]
    
    for dataset in datasets:
        path = pipelines_dir / f"{dataset}_pipeline.joblib"
        if not path.exists():
            pytest.skip(f"Fitted pipeline file not found at {path}. Skipping load smoke test.")
            
        loaded_pipeline = PreprocessingPipeline.load(str(path))
        assert loaded_pipeline.pipeline_ is not None
        assert "imputer" in loaded_pipeline.pipeline_.named_steps
        assert "engineer" in loaded_pipeline.pipeline_.named_steps

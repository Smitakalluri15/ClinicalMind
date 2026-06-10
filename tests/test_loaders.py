import os
import pytest
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.data.loaders import DatasetLoader


@pytest.fixture
def loader():
    return DatasetLoader()


def test_load_uci_heart_disease(tmp_path, loader):
    # UCI Heart Disease contains 14 columns, target is 'num', handle '?' as NaN, recode >0 to 1
    data = [
        [63.0, 1.0, 1.0, 145.0, 233.0, 1.0, 2.0, 150.0, 0.0, 2.3, 3.0, "0.0", "6.0", 0],
        [67.0, 1.0, 4.0, 160.0, 286.0, 0.0, 2.0, 108.0, 1.0, 1.5, 2.0, "3.0", "3.0", 2],
        [67.0, 1.0, 4.0, 120.0, 229.0, 0.0, 2.0, 129.0, 1.0, 2.6, 2.0, "2.0", "7.0", 1],
        [37.0, 1.0, 3.0, 130.0, 250.0, 0.0, 0.0, 187.0, 0.0, 3.5, 3.0, "0.0", "?", 0]
    ]
    filepath = tmp_path / "heart.data"
    df_raw = pd.DataFrame(data)
    df_raw.to_csv(filepath, index=False, header=False)

    X, y, feature_names, metadata = loader.load_uci_heart_disease(str(filepath))

    # Assert shape (4 rows, 13 features)
    assert X.shape == (4, 13)
    assert y.shape == (4,)
    
    # Assert recoded target (0 stays 0, >0 becomes 1)
    assert list(y) == [0, 1, 1, 0]
    
    # Check that '?' was correctly handled as NaN
    assert pd.isna(X.loc[3, 'thal'])
    
    # Check metadata elements
    assert metadata['dataset_name'] == "uci_heart_disease"
    assert metadata['n_samples'] == 4
    assert metadata['n_features'] == 13
    assert metadata['n_classes'] == 2
    assert metadata['class_distribution'] == {"0": 2, "1": 2}
    assert metadata['missing_value_counts']['thal'] == 1


def test_load_pima_diabetes(tmp_path, loader):
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    data = [
        [6, 148, 72, 35, 0, 33.6, 0.627, 50, 1],
        [1, 85, 66, 29, 0, 26.6, 0.351, 31, 0],
        [8, 183, 64, 0, 0, 23.3, 0.672, 32, 1]
    ]
    filepath = tmp_path / "pima.csv"
    df_raw = pd.DataFrame(data, columns=cols)
    df_raw.to_csv(filepath, index=False)

    X, y, feature_names, metadata = loader.load_pima_diabetes(str(filepath))

    assert X.shape == (3, 8)
    assert y.shape == (3,)
    
    # Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI should be replaced with NaN
    assert pd.isna(X.loc[0, 'Insulin'])
    assert pd.isna(X.loc[2, 'SkinThickness'])
    
    # Pregnancies and Age zeros (if any) are valid, so they should not be converted
    assert X.loc[2, 'Pregnancies'] == 8
    
    assert metadata['dataset_name'] == "pima_indians_diabetes"
    assert metadata['missing_value_counts']['Insulin'] == 3


def test_load_framingham(tmp_path, loader):
    cols = [
        'male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 'BPMeds',
        'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP',
        'diaBP', 'BMI', 'heartRate', 'glucose', 'TenYearCHD'
    ]
    data = [
        [1, 39, 4, 0, 0, 0, 0, 0, 0, 195, 106, 70, 26.97, 80, 77, 0],
        [0, 46, 2, 0, 0, 0, 0, 0, 0, 250, 121, 81, 28.73, 95, 76, np.nan],
        [1, 48, 1, 1, 20, 0, 0, 0, 0, 245, 127.5, 80, 25.34, 75, 70, 1]
    ]
    filepath = tmp_path / "framingham.csv"
    df_raw = pd.DataFrame(data, columns=cols)
    df_raw.to_csv(filepath, index=False)

    X, y, feature_names, metadata = loader.load_framingham(str(filepath))

    # The row with TenYearCHD=NaN must be dropped
    assert X.shape == (2, 15)
    assert y.shape == (2,)
    assert list(y) == [0, 1]
    assert metadata['n_samples'] == 2


def test_load_symptom_disease(tmp_path, loader):
    cols = ['prognosis', 'Symptom_1', 'Symptom_2']
    data = [
        ['Fungal infection', 'itching', 'skin_rash'],
        ['Allergy', 'skin_rash', ''],
        ['Fungal infection', 'itching', '']
    ]
    filepath = tmp_path / "symptoms.csv"
    df_raw = pd.DataFrame(data, columns=cols)
    df_raw.to_csv(filepath, index=False)

    X, y, feature_names, metadata = loader.load_symptom_disease(str(filepath))

    # Assert shape (3 rows, 2 unique symptoms: 'itching' and 'skin_rash')
    assert X.shape == (3, 2)
    assert set(X.columns) == {'itching', 'skin_rash'}
    assert y.shape == (3,)
    
    # Assert values
    assert X.loc[0, 'itching'] == 1
    assert X.loc[0, 'skin_rash'] == 1
    assert X.loc[1, 'itching'] == 0
    assert X.loc[1, 'skin_rash'] == 1
    assert X.loc[2, 'itching'] == 1
    assert X.loc[2, 'skin_rash'] == 0

    # Assert label encoder exists and classes are fit
    assert 'label_encoder' in metadata
    le = metadata['label_encoder']
    assert list(le.classes_) == ['Allergy', 'Fungal infection']
    assert list(y) == [1, 0, 1]


def test_load_real_symptom_disease(loader):
    real_path = "data/raw/kaggle_symptom_disease/dataset.csv"
    if not os.path.exists(real_path):
        pytest.skip("Real symptom disease dataset not found.")
        
    X, y, feature_names, metadata = loader.load_symptom_disease(real_path)
    
    # Assert X shape is approx (4920, 131)
    assert abs(X.shape[0] - 4920) < 50
    assert X.shape[1] == 131
    
    # Assert all X values are binary (0 or 1)
    assert np.all(X.isin([0, 1]).values)
    
    # Assert no column names contain "Symptom_1_" prefix pattern
    assert not any(col.startswith("Symptom_1_") for col in X.columns)


def test_load_all_missing_dir(loader):
    # Should handle missing directory gracefully and return empty dict
    results = loader.load_all("/nonexistent_directory_clinical_mind")
    assert results == {}

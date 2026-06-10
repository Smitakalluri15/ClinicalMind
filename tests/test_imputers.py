import pytest
import pandas as pd
import numpy as np
from src.data.imputers import ClinicalImputer


def test_clinical_imputer_pima_workflow():
    # 1. Create Mock data mimicking PIMA dataset
    data = {
        'Pregnancies': [2, 5, 0, 1],
        'Glucose': [120.0, np.nan, 90.0, 150.0],  # vital
        'BloodPressure': [80.0, 70.0, np.nan, 90.0],  # vital
        'SkinThickness': [20.0, 30.0, 25.0, np.nan],  # vital
        'Insulin': [100.0, np.nan, 150.0, np.nan],  # lab (outlier-prone, use median)
        'DiabetesPedigreeFunction': [0.51, 0.35, np.nan, 0.82],  # lab
        'BMI': [25.4, 30.1, 28.5, np.nan],  # vital
        'Age': [25, 45, 30, 35],  # vital (int)
        'Gender': ['F', 'F', 'F', 'F']  # categorical (object)
    }
    X = pd.DataFrame(data)

    # Instantiate using PIMA class factory
    imputer = ClinicalImputer.for_pima(strategy='knn', n_neighbors=2)
    imputer.fit(X)

    # 2. Check clinical column grouping classifications
    assert 'Glucose' in imputer.knn_cols_
    assert 'Insulin' in imputer.median_cols_
    assert 'Gender' in imputer.cat_cols_

    X_imputed = imputer.transform(X)

    # 3. Assert shapes and data types are preserved
    assert X_imputed.shape == X.shape
    assert X_imputed['Age'].dtype == X['Age'].dtype
    assert X_imputed['Gender'].dtype == X['Gender'].dtype

    # 4. Assert zero missing values remain in the transformed dataframe
    assert X_imputed.isnull().sum().sum() == 0

    # 5. Assert imputation report has accurate statistics
    report = imputer.get_imputation_report()
    assert isinstance(report, pd.DataFrame)
    assert report.shape[0] == 9
    
    insulin_row = report[report['feature_name'] == 'Insulin']
    assert insulin_row['missing_before'].values[0] == 2
    assert insulin_row['missing_after'].values[0] == 0
    assert insulin_row['strategy_used'].values[0] == 'Median'

    glucose_row = report[report['feature_name'] == 'Glucose']
    assert glucose_row['missing_before'].values[0] == 1
    assert glucose_row['missing_after'].values[0] == 0
    assert glucose_row['strategy_used'].values[0].startswith('KNN')


def test_clinical_imputer_validation_error():
    # If a column remains NaN after transform (e.g. if we pass a completely new column filled with NaNs)
    data = {
        'Glucose': [120.0, 110.0, 90.0, 150.0],
        'Insulin': [100.0, 120.0, 150.0, 130.0]
    }
    X = pd.DataFrame(data)
    imputer = ClinicalImputer(strategy='knn')
    imputer.fit(X)

    # Create a test dataframe where a column is added filled entirely with NaNs
    X_bad = pd.DataFrame({
        'Glucose': [120.0, 110.0, 90.0, 150.0],
        'Insulin': [100.0, 120.0, 150.0, 130.0],
        'NewCol': [np.nan, np.nan, np.nan, np.nan]
    })

    # Fit a new imputer
    imputer_bad = ClinicalImputer(strategy='knn')
    imputer_bad.fit(X_bad)

    # Transform should raise ValueError because 'NewCol' has only NaNs and KNN cannot impute them
    with pytest.raises(ValueError) as excinfo:
        imputer_bad.transform(X_bad)
    
    assert "Validation failed" in str(excinfo.value)

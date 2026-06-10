import os
import pickle
import pytest
import pandas as pd
import numpy as np
from src.data.feature_engineering import ClinicalFeatureEngineer


@pytest.fixture
def engineer():
    return ClinicalFeatureEngineer()


def test_pima_engineering(engineer):
    # Mock data for PIMA
    data = {
        'Pregnancies': [2, 6],
        'Glucose': [120, 160],
        'BloodPressure': [80, 70],
        'SkinThickness': [20, 30],
        'Insulin': [100, 200],
        'BMI': [25.0, 30.0],
        'DiabetesPedigreeFunction': [0.5, 0.3],
        'Age': [30, 40]
    }
    df = pd.DataFrame(data)

    df_eng = engineer._engineer_features(df, "pima_indians_diabetes")

    # 1. glucose_insulin_ratio = Glucose / (Insulin + 1)
    assert np.isclose(df_eng.loc[0, 'glucose_insulin_ratio'], 120.0 / 101.0)
    
    # 2. bmi_age_interaction = BMI * Age
    assert df_eng.loc[0, 'bmi_age_interaction'] == 25.0 * 30.0
    
    # 3. high_glucose_flag = (Glucose > 140)
    assert df_eng.loc[0, 'high_glucose_flag'] == 0
    assert df_eng.loc[1, 'high_glucose_flag'] == 1
    
    # 4. pregnancy_age_risk = Pregnancies * (Age / 10)
    assert np.isclose(df_eng.loc[0, 'pregnancy_age_risk'], 2.0 * 3.0)

    # Fit & transform
    engineer.fit(df, "pima_indians_diabetes")
    df_trans = engineer.transform(df, "pima_indians_diabetes")

    # Assert column structures
    assert 'glucose_insulin_ratio' in df_trans.columns
    assert 'high_glucose_flag_0' in df_trans.columns
    assert 'high_glucose_flag_1' in df_trans.columns

    # Inverse transform to original unscaled values
    df_inv = engineer.inverse_transform(df_trans, "pima_indians_diabetes")
    assert np.isclose(df_inv.loc[0, 'glucose_insulin_ratio'], df_eng.loc[0, 'glucose_insulin_ratio'])


def test_uci_engineering(engineer):
    # Mock data for UCI
    data = {
        'age': [50, 60],
        'sex': [1, 0],
        'cp': [3, 4],
        'trestbps': [130, 140],
        'chol': [240, 300],
        'fbs': [0, 1],
        'restecg': [0, 2],
        'thalach': [150, 120],
        'exang': [1, 0],
        'oldpeak': [1.5, 2.0],
        'slope': [2, 1],
        'ca': [0, 1],
        'thal': [3, 6]
    }
    df = pd.DataFrame(data)
    df_eng = engineer._engineer_features(df, "uci_heart_disease")

    # 1. chol_age_ratio = Chol / Age
    assert np.isclose(df_eng.loc[0, 'chol_age_ratio'], 240.0 / 50.0)

    # 2. max_heart_rate_reserve = 220 - Age - Thalach
    assert df_eng.loc[0, 'max_heart_rate_reserve'] == 220 - 50 - 150

    # 3. angina_exercise_flag = (exang == 1) & (slope == 2)
    assert df_eng.loc[0, 'angina_exercise_flag'] == 1
    assert df_eng.loc[1, 'angina_exercise_flag'] == 0

    # Fit & transform
    engineer.fit(df, "uci_heart_disease")
    df_trans = engineer.transform(df, "uci_heart_disease")
    assert 'chol_age_ratio' in df_trans.columns
    assert 'angina_exercise_flag_1' in df_trans.columns


def test_framingham_engineering(engineer):
    # Mock data for Framingham
    data = {
        'male': [1, 0],
        'age': [45, 55],
        'education': [2, 3],
        'currentSmoker': [1, 0],
        'cigsPerDay': [20, 0],
        'BPMeds': [0, 1],
        'prevalentStroke': [0, 0],
        'prevalentHyp': [1, 1],
        'diabetes': [0, 1],
        'totChol': [220, 260],
        'sysBP': [145, 130],
        'diaBP': [95, 80],
        'BMI': [26.0, 29.0],
        'heartRate': [80, 75],
        'glucose': [85, 110]
    }
    df = pd.DataFrame(data)
    df_eng = engineer._engineer_features(df, "framingham_heart_study")

    # 1. pack_years = (cigsPerDay / 20) * Age
    assert np.isclose(df_eng.loc[0, 'pack_years'], 45.0)
    assert np.isclose(df_eng.loc[1, 'pack_years'], 0.0)

    # 2. pulse_pressure = sysBP - diaBP
    assert df_eng.loc[0, 'pulse_pressure'] == 50.0

    # 3. hypertension_flag = (sysBP > 140) | (diaBP > 90)
    assert df_eng.loc[0, 'hypertension_flag'] == 1
    assert df_eng.loc[1, 'hypertension_flag'] == 0


def test_mimic_engineering(engineer):
    # Mock data for MIMIC-IV pivoted timeseries
    data = {
        'vital_220045_h0': [80.0, 90.0],
        'vital_220045_h1': [85.0, 95.0],
        'vital_220179_h0': [120.0, 110.0],
        'vital_220179_h1': [130.0, 115.0],
        'vital_220277_h0': [98.0, 95.0],
        'vital_220277_h1': [99.0, 96.0],
        'age_at_admission': [45.0, 60.0],
        'los': [3.5, 4.2],
        'gender_binary': [1, 0]
    }
    df = pd.DataFrame(data)
    df_eng = engineer._engineer_features(df, "mimic_iv")

    # HR mean: 82.5, SysBP mean: 125.0, SpO2 mean: 98.5
    # shock_index = 82.5 / 125.0
    assert np.isclose(df_eng.loc[0, 'shock_index'], 82.5 / 125.0)

    # spo2_hr_ratio = 98.5 / 82.5
    assert np.isclose(df_eng.loc[0, 'spo2_hr_ratio'], 98.5 / 82.5)

    # vital_instability_score: sum of CVs
    hr_cv = np.std([80.0, 85.0], ddof=1) / 82.5
    bp_cv = np.std([120.0, 130.0], ddof=1) / 125.0
    spo2_cv = np.std([98.0, 99.0], ddof=1) / 98.5
    assert np.isclose(df_eng.loc[0, 'vital_instability_score'], hr_cv + bp_cv + spo2_cv)


def test_engineer_serialization(tmp_path, engineer):
    data = {
        'Pregnancies': [2, 6],
        'Glucose': [120, 160],
        'BloodPressure': [80, 70],
        'SkinThickness': [20, 30],
        'Insulin': [100, 200],
        'BMI': [25.0, 30.0],
        'DiabetesPedigreeFunction': [0.5, 0.3],
        'Age': [30, 40]
    }
    df = pd.DataFrame(data)
    engineer.fit(df, "pima_indians_diabetes")
    df_trans = engineer.transform(df, "pima_indians_diabetes")

    # Serialize using pickle
    pkl_file = tmp_path / "clinical_engineer.pkl"
    with open(pkl_file, "wb") as f:
        pickle.dump(engineer, f)

    # De-serialize
    with open(pkl_file, "rb") as f:
        loaded_engineer = pickle.load(f)

    # Assert behavior consistency after load
    df_trans_loaded = loaded_engineer.transform(df, "pima_indians_diabetes")
    assert df_trans.equals(df_trans_loaded)
    assert loaded_engineer.dataset_name_ == "pima_indians_diabetes"

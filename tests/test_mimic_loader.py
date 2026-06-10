import os
import pytest
import pandas as pd
import numpy as np
from src.data.mimic_loader import MIMICLoader


@pytest.fixture
def mimic_loader():
    return MIMICLoader()


def test_mimic_loader_workflow(tmp_path, mimic_loader):
    # 1. Create Mock patients.csv
    patients_data = {
        'subject_id': [10001, 10002, 10003],
        'gender': ['M', 'F', 'M'],
        'anchor_age': [45, 60, 30],
        'anchor_year': [2150, 2160, 2180]
    }
    pd.DataFrame(patients_data).to_csv(tmp_path / 'patients.csv', index=False)

    # 2. Create Mock admissions.csv
    admissions_data = {
        'subject_id': [10001, 10002, 10003],
        'hadm_id': [20001, 20002, 20003],
        'admittime': ['2150-05-15 12:00:00', '2160-06-20 14:00:00', '2180-07-25 18:00:00'],
        'dischtime': ['2150-05-20 12:00:00', '2160-06-25 14:00:00', '2180-07-28 18:00:00'],
        'deathtime': [np.nan, np.nan, np.nan],
        'admission_type': ['EMERGENCY', 'ELECTIVE', 'URGENT'],
        'insurance': ['Medicare', 'Medicaid', 'Other'],
        'hospital_expire_flag': [0, 0, 1]
    }
    pd.DataFrame(admissions_data).to_csv(tmp_path / 'admissions.csv', index=False)

    # 3. Create Mock icustays.csv
    icustays_data = {
        'subject_id': [10001, 10002, 10003],
        'hadm_id': [20001, 20002, 20003],
        'stay_id': [30001, 30002, 30003],
        'intime': ['2150-05-15 13:00:00', '2160-06-20 15:00:00', '2180-07-25 19:00:00'],
        'outtime': ['2150-05-20 13:00:00', '2160-06-25 15:00:00', '2180-07-28 19:00:00'],
        'los': [5.0, 5.0, 3.0]
    }
    pd.DataFrame(icustays_data).to_csv(tmp_path / 'icustays.csv', index=False)

    # 4. Create Mock chartevents.csv
    # 220045: heart rate, 220277: SpO2
    chartevents_data = {
        'subject_id': [10001, 10001, 10002],
        'hadm_id': [20001, 20001, 20002],
        'stay_id': [30001, 30001, 30002],
        'charttime': ['2150-05-15 14:00:00', '2150-05-15 15:00:00', '2160-06-20 16:00:00'],
        'itemid': [220045, 220277, 220045],
        'valuenum': [80.0, 98.0, 75.0]
    }
    pd.DataFrame(chartevents_data).to_csv(tmp_path / 'chartevents.csv', index=False)

    # 5. Create Mock labevents.csv
    # 50912: Creatinine
    labevents_data = {
        'subject_id': [10001, 10002, 10003],
        'hadm_id': [20001, 20002, 20003],
        'charttime': ['2150-05-15 14:00:00', '2160-06-20 16:00:00', '2180-07-25 20:00:00'],
        'itemid': [50912, 50912, 50912],
        'valuenum': [1.2, 0.8, 1.5]
    }
    pd.DataFrame(labevents_data).to_csv(tmp_path / 'labevents.csv', index=False)

    # 6. Create Mock diagnoses_icd.csv
    diagnoses_data = {
        'subject_id': [10001, 10002],
        'hadm_id': [20001, 20002],
        'icd_code': ['41091', '25000'],
        'icd_version': [9, 9]
    }
    pd.DataFrame(diagnoses_data).to_csv(tmp_path / 'diagnoses_icd.csv', index=False)

    # --- Executing MIMICLoader Methods ---

    # 1. Test load_cohort
    cohort = mimic_loader.load_cohort(str(tmp_path), dry_run=True)
    assert len(cohort) == 3
    assert 'hospital_expire_flag' in cohort.columns
    assert set(cohort['subject_id']) == {10001, 10002, 10003}

    # 2. Test load_diagnoses
    diag = mimic_loader.load_diagnoses(str(tmp_path), subject_ids=[10001, 10002], dry_run=True)
    assert len(diag) == 2

    # 3. Test load_vitals_chunked
    vitals = mimic_loader.load_vitals_chunked(
        str(tmp_path / 'chartevents.csv'),
        subject_ids=[10001, 10002],
        itemids=[220045, 220277],
        dry_run=True
    )
    # The first row of chartevents is at 2150-05-15 14:00:00.
    # The cohort stay_id 30001 intime is 2150-05-15 13:00:00.
    # Difference is 1 hour, so hour_bin = 1.
    assert (30001, 1) in vitals.index
    # Column should be vital itemids
    assert 220045 in vitals.columns
    assert 220277 in vitals.columns

    # 4. Test load_labs_chunked
    labs = mimic_loader.load_labs_chunked(
        str(tmp_path / 'labevents.csv'),
        subject_ids=[10001, 10002, 10003],
        dry_run=True
    )
    assert (30001, 1) in labs.index
    assert 50912 in labs.columns

    # 5. Test build_static_features
    static = mimic_loader.build_static_features(cohort)
    # 3 stays, 3 columns (age_at_admission, gender_binary, los) + one-hot categories
    assert static.shape[0] == 3
    assert 'age_at_admission' in static.columns
    assert 'gender_binary' in static.columns
    assert 'los' in static.columns
    assert list(static['age_at_admission']) == [45, 60, 30]

    # 6. Test merge_features
    X, y = mimic_loader.merge_features(cohort, vitals, labs, static)
    assert X.shape[0] == 3
    assert len(y) == 3
    assert list(y) == [0, 0, 1]
    
    # Check that vitals were forward filled over 48 hours
    # Column names are like vital_220045_h0, vital_220045_h1, etc.
    assert 'vital_220045_h0' in X.columns
    assert 'vital_220045_h47' in X.columns
    # Check that labs were aggregated to mean/std
    assert 'lab_50912_mean' in X.columns
    assert 'lab_50912_std' in X.columns

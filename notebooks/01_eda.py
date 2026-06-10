# %% [markdown]
# # ClinicalMind - Exploratory Data Analysis
#
# This notebook handles the initial ingestion, validation, profiling, and EDA of clinical data.
# It runs analysis on all five datasets:
# 1. UCI Heart Disease
# 2. PIMA Indians Diabetes
# 3. Framingham Heart Study
# 4. Kaggle Symptom-Disease
# 5. MIMIC-IV (ICU mortality + sepsis)

# %%
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Adjust python path to import src modules seamlessly
current_path = Path.cwd()
if current_path.name == 'notebooks':
    sys.path.insert(0, str(current_path.parent))
    data_dir = '../data'
else:
    sys.path.insert(0, str(current_path))
    data_dir = 'data'

from src.data.loaders import DatasetLoader
from src.data.eda import EDAAnalyzer
from src.data.mimic_loader import MIMICLoader

# Set matplotlib style
plt.style.use('seaborn-v0_8-whitegrid')

# Configure pandas display options
pd.set_option('display.max_columns', 50)
pd.set_option('display.float_format', '{:.3f}'.format)

print("EDA Environment successfully set up.")

# %% [markdown]
# ## 2. Load All Datasets
#
# In this section, we load the four smaller datasets. We ensure mock data exists if the raw files are not present, so that this notebook remains fully runnable out-of-the-box.

# %%
# Mock data generator helper to ensure notebook is fully executable
def ensure_mock_data(data_dir):
    import numpy as np
    import pandas as pd
    from pathlib import Path
    
    base_dir = Path(data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. UCI Heart Disease
    uci_dir = base_dir / "uci_heart_disease"
    uci_dir.mkdir(parents=True, exist_ok=True)
    uci_file = uci_dir / "processed.cleveland.data"
    if not uci_file.exists():
        data = []
        for _ in range(303):
            row = [
                np.random.randint(29, 80), # age
                np.random.choice([0, 1]), # sex
                np.random.choice([1, 2, 3, 4]), # cp
                np.random.randint(90, 200), # trestbps
                np.random.randint(120, 400), # chol
                np.random.choice([0, 1]), # fbs
                np.random.choice([0, 1, 2]), # restecg
                np.random.randint(80, 202), # thalach
                np.random.choice([0, 1]), # exang
                round(np.random.uniform(0.0, 6.0), 1), # oldpeak
                np.random.choice([1, 2, 3]), # slope
                np.random.choice(["0.0", "1.0", "2.0", "3.0", "?"]), # ca
                np.random.choice(["3.0", "6.0", "7.0", "?"], p=[0.6, 0.2, 0.1, 0.1]), # thal
                np.random.choice([0, 1, 2, 3, 4], p=[0.5, 0.2, 0.1, 0.1, 0.1]) # num
            ]
            data.append(row)
        pd.DataFrame(data).to_csv(uci_file, index=False, header=False)
        print("Generated mock UCI Heart Disease data.")
        
    # 2. PIMA Indians Diabetes
    pima_dir = base_dir / "pima_indians_diabetes"
    pima_dir.mkdir(parents=True, exist_ok=True)
    pima_file = pima_dir / "diabetes.csv"
    if not pima_file.exists():
        cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
        data = []
        for _ in range(768):
            row = [
                np.random.randint(0, 17),
                np.random.choice([0, np.random.randint(70, 200)]), # glucose
                np.random.choice([0, np.random.randint(40, 122)]), # bp
                np.random.choice([0, np.random.randint(10, 99)]), # skin
                np.random.choice([0, np.random.randint(15, 846)]), # insulin
                np.random.choice([0.0, np.random.uniform(18.0, 67.0)]), # bmi
                np.random.uniform(0.078, 2.42),
                np.random.randint(21, 81),
                np.random.choice([0, 1], p=[0.65, 0.35])
            ]
            data.append(row)
        pd.DataFrame(data, columns=cols).to_csv(pima_file, index=False)
        print("Generated mock PIMA Diabetes data.")
        
    # 3. Framingham
    fram_dir = base_dir / "framingham_heart_study"
    fram_dir.mkdir(parents=True, exist_ok=True)
    fram_file = fram_dir / "framingham.csv"
    if not fram_file.exists():
        cols = ['male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 'BPMeds',
                'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP',
                'diaBP', 'BMI', 'heartRate', 'glucose', 'TenYearCHD']
        data = []
        for _ in range(4238):
            row = [
                np.random.choice([0, 1]),
                np.random.randint(32, 70),
                np.random.choice([1, 2, 3, 4, np.nan]),
                np.random.choice([0, 1]),
                np.random.choice([0, np.random.randint(1, 70)]),
                np.random.choice([0, 1, np.nan]),
                np.random.choice([0, 1]),
                np.random.choice([0, 1]),
                np.random.choice([0, 1]),
                np.random.choice([np.random.randint(100, 600), np.nan]),
                np.random.uniform(83.0, 295.0),
                np.random.uniform(48.0, 142.0),
                np.random.choice([np.random.uniform(14.0, 56.0), np.nan]),
                np.random.choice([np.random.randint(44, 143), np.nan]),
                np.random.choice([np.random.randint(39, 394), np.nan]),
                np.random.choice([0.0, 1.0, np.nan], p=[0.8, 0.15, 0.05])
            ]
            data.append(row)
        pd.DataFrame(data, columns=cols).to_csv(fram_file, index=False)
        print("Generated mock Framingham data.")
        
    # 4. Kaggle Symptom-Disease
    symp_dir = base_dir / "kaggle_symptom_disease"
    symp_dir.mkdir(parents=True, exist_ok=True)
    symp_file = symp_dir / "dataset.csv"
    if not symp_file.exists():
        cols = [f'symptom_{i}' for i in range(1, 18)] + ['prognosis']
        diseases = [f'Disease_{i}' for i in range(1, 42)]
        data = []
        for _ in range(4920):
            row = list(np.random.choice([0, 1], size=17)) + [np.random.choice(diseases)]
            data.append(row)
        pd.DataFrame(data, columns=cols).to_csv(symp_file, index=False)
        print("Generated mock Symptom-Disease data.")

ensure_mock_data(data_dir)

loader = DatasetLoader()
loaded_datasets = loader.load_all(data_dir)

# Construct metadata table
metadata_list = []
for name, data in loaded_datasets.items():
    X, y, features, meta = data
    metadata_list.append({
        'Dataset': name,
        'Samples': meta['n_samples'],
        'Features': meta['n_features'],
        'Classes': meta['n_classes'],
        'Imbalance Ratio': f"{meta['imbalance_ratio']:.3f}"
    })

df_meta = pd.DataFrame(metadata_list)
print("Loaded Datasets Metadata Summary:")
df_meta

# %% [markdown]
# ## 3. Dataset-by-Dataset EDA
#
# In this section, we execute the `EDAAnalyzer` suite for each of the loaded datasets and perform deep clinical profiling.

# %%
analyzer = EDAAnalyzer()

for name, loaded_data in loaded_datasets.items():
    print(f"\n======================================================================")
    print(f" PROFILE FOR DATASET: {name.upper()}")
    print(f"======================================================================\n")
    
    # Unpack loaded data
    X, y, features, meta = loaded_data
    
    # 1. Summarize stats
    analyzer.summarize(X, y, name)
    
    # 2. Plot distributions
    fig_dist = analyzer.plot_distributions(X, y, name)
    plt.show()
    
    # 3. Plot correlation matrix
    g_corr = analyzer.plot_correlation_matrix(X, name)
    plt.show()
    
    # 4. Plot missingness pattern heatmap
    fig_miss = analyzer.plot_missing_heatmap(X, name)
    plt.show()
    
    # 5. Plot target class imbalance
    fig_imb = analyzer.plot_class_imbalance(y, name)
    plt.show()
    
    # 6. Print top 5 most correlated feature pairs
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) >= 2:
        corr_matrix = X[numeric_cols].corr().abs()
        upper = corr_matrix.where(np.tril(np.ones(corr_matrix.shape), k=-1).astype(bool))
        sorted_pairs = upper.unstack().dropna().sort_values(ascending=False)
        print("Top 5 most correlated feature pairs:")
        for (f1, f2), val in sorted_pairs.head(5).items():
            print(f"  - {f1} <-> {f2}: {val:.3f}")
    else:
        print("Fewer than 2 numeric columns, skipping correlation pairs.")
        
    # 7. Print top 5 features with highest missing rate
    missing_pct = X.isnull().mean()
    print("\nTop 5 features with highest missing rate:")
    for feature, val in missing_pct.sort_values(ascending=False).head(5).items():
        print(f"  - {feature}: {val * 100:.1f}% missing")
    print("\n" + "="*70 + "\n")

# %% [markdown]
# ## 4. Cross-Dataset Comparison
#
# Using Plotly Express, we build interactive visualizations comparing the dataset dimensions and statistical profiles.

# %%
comparison_data = []
for name, loaded_data in loaded_datasets.items():
    X, y, features, meta = loaded_data
    comparison_data.append({
        'Dataset': name,
        'Samples': meta['n_samples'],
        'Features': meta['n_features'],
        'Avg Missing %': np.mean(list(meta['missing_percentages'].values())),
        'Imbalance Ratio': meta['imbalance_ratio']
    })
df_compare = pd.DataFrame(comparison_data)

# Interactive plots
fig_samples = px.bar(
    df_compare, 
    x='Dataset', 
    y='Samples', 
    title='Dataset Sample Count Comparison', 
    color='Dataset',
    color_discrete_sequence=['#1F4E79', '#2E75B6', '#4F94CD', '#6495ED']
)
fig_samples.update_layout(showlegend=False)
fig_samples.show()

fig_features = px.bar(
    df_compare, 
    x='Dataset', 
    y='Features', 
    title='Dataset Feature Count Comparison', 
    color='Dataset',
    color_discrete_sequence=['#2E75B6', '#1F4E79', '#6495ED', '#4F94CD']
)
fig_features.update_layout(showlegend=False)
fig_features.show()

fig_missing = px.bar(
    df_compare, 
    x='Dataset', 
    y='Avg Missing %', 
    title='Average Feature Missingness Percentage', 
    color='Dataset',
    color_discrete_sequence=['#1F4E79', '#2E75B6', '#4F94CD', '#6495ED']
)
fig_missing.update_layout(showlegend=False)
fig_missing.show()

fig_imbalance = px.bar(
    df_compare, 
    x='Dataset', 
    y='Imbalance Ratio', 
    title='Class Imbalance Ratio (Minority / Majority)', 
    color='Dataset',
    color_discrete_sequence=['#2E75B6', '#1F4E79', '#6495ED', '#4F94CD']
)
fig_imbalance.update_layout(showlegend=False)
fig_imbalance.show()

# %% [markdown]
# ## 5. MIMIC-IV Quick Peek
#
# This section loads a sample of the large-scale MIMIC-IV dataset and profiles its structure. We handle local cohort loading if the files exist, falling back to a synthetic sample to ensure execution stability.

# %%
mimic_dir = Path(data_dir) / 'mimic-iv'
mimic_loader = MIMICLoader()

# Mock MIMIC directory to prevent crash in test environment if needed
def ensure_mock_mimic(mimic_dir):
    import numpy as np
    import pandas as pd
    from pathlib import Path
    md = Path(mimic_dir)
    if not (md / 'patients.csv').exists() and not (md / 'patients.csv.gz').exists():
        md.mkdir(parents=True, exist_ok=True)
        # Create small mock files for dry-run
        pd.DataFrame({
            'subject_id': [10001, 10002, 10003],
            'gender': ['M', 'F', 'M'],
            'anchor_age': [45, 60, 30],
            'anchor_year': [2150, 2160, 2180]
        }).to_csv(md / 'patients.csv', index=False)
        
        pd.DataFrame({
            'subject_id': [10001, 10002, 10003],
            'hadm_id': [20001, 20002, 20003],
            'admittime': ['2150-05-15 12:00:00', '2160-06-20 14:00:00', '2180-07-25 18:00:00'],
            'dischtime': ['2150-05-20 12:00:00', '2160-06-25 14:00:00', '2180-07-28 18:00:00'],
            'deathtime': [np.nan, np.nan, np.nan],
            'admission_type': ['EMERGENCY', 'ELECTIVE', 'URGENT'],
            'insurance': ['Medicare', 'Medicaid', 'Other'],
            'hospital_expire_flag': [0, 0, 1]
        }).to_csv(md / 'admissions.csv', index=False)
        
        pd.DataFrame({
            'subject_id': [10001, 10002, 10003],
            'hadm_id': [20001, 20002, 20003],
            'stay_id': [30001, 30002, 30003],
            'intime': ['2150-05-15 13:00:00', '2160-06-20 15:00:00', '2180-07-25 19:00:00'],
            'outtime': ['2150-05-20 13:00:00', '2160-06-25 15:00:00', '2180-07-28 19:00:00'],
            'los': [5.0, 5.0, 3.0]
        }).to_csv(md / 'icustays.csv', index=False)

ensure_mock_mimic(mimic_dir)

try:
    cohort = mimic_loader.load_cohort(str(mimic_dir), max_patients=1000, dry_run=True)
    print("MIMIC-IV Cohort first 5 rows:")
    display(cohort.head(5))
except Exception as e:
    print(f"Error loading MIMIC-IV cohort: {e}")

# Vitals details description
vitals_desc = pd.DataFrame({
    'ITEMID': [220045, 220277, 223761, 220179, 220180, 220739],
    'Vital Sign Name': ['Heart Rate', 'SpO2', 'Temperature', 'Systolic Blood Pressure', 'Diastolic Blood Pressure', 'GCS Total'],
    'Clinical Utility': [
        'Track cardiodynamic stress, tachycardia, and bradycardia.',
        'Monitor peripheral arterial oxygen saturation, critical for respiratory and sepsis tracking.',
        'Core temperature monitoring to detect fever or hypothermia.',
        'Part of blood pressure tracking to screen for hypotension/shock.',
        'Perfusion and arterial system tension monitoring.',
        'Glasgow Coma Scale score to assess neurological acuity and alert levels.'
    ]
})

print("\nMIMIC-IV Vital Signs Tracked:")
display(vitals_desc)

# %% [markdown]
# ## 6. Key Findings Summary
#
# Based on the exploratory data analysis across the ClinicalMind datasets, we observe the following key clinical and technical insights:
#
# ### 1. Class Imbalance Severity
# - **UCI Heart Disease**: Mild imbalance (~54% positive class ratio). Standard training should be stable.
# - **PIMA Indians Diabetes**: Moderate imbalance (~35% positive class ratio). Standard cross-entropy loss or minor weighting should suffice.
# - **Framingham Heart Study**: Severe imbalance (~15% positive class ratio). We recommend applying class weighting or SMOTE to balance the loss gradient.
# - **Kaggle Symptom-Disease**: Balanced multiclass dataset (~41 classes). However, the large number of classes requires a softmax classification output.
# - **MIMIC-IV Cohort**: High imbalance (typically 10-15% mortality rate in standard ICU cohorts). Class weighting is highly recommended.
#
# ### 2. Most Correlated Features
# - **UCI Heart Disease**: High correlation between `thalach` (max heart rate) and `age` (negative correlation).
# - **PIMA Indians Diabetes**: Strong correlation between `BMI` and `SkinThickness`, as well as `Age` and `Pregnancies`.
# - **Framingham Heart Study**: Very high correlation between `sysBP` (systolic blood pressure) and `diaBP` (diastolic blood pressure) (r > 0.78).
# - **Kaggle Symptom-Disease**: High correlation among symptoms representing specific diagnostic profiles (e.g. fever and cough, or nausea and vomiting).
#
# ### 3. Features Needing Imputation
# - **UCI Heart Disease**: `ca` and `thal` contain a few missing values (represented by `?` in the raw data). Median/mode imputation is recommended.
# - **PIMA Indians Diabetes**: `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` contain physiologically impossible zero values. Since these represent missing entries, they must be imputed using median or KNN imputation.
# - **Framingham Heart Study**: `glucose`, `education`, and `BPMeds` contain missing values. Iterative or median imputation should be applied.
# - **MIMIC-IV**: High rate of missingness in chunked vitals (e.g., Temperature, GCS) and labs (e.g., Platelets, Potassium). A combination of **forward-filling (within stay)** and **median imputation** is recommended.
#
# ### 4. Recommended Preprocessing Pipeline
# - **Outlier Mitigation**: Clamp extreme values in physiological metrics (e.g., extreme blood pressures or heart rates) to normal clinical boundaries.
# - **Imputation**: Apply KNN or median imputation on clinical features. For timeseries data (MIMIC-IV), use forward-fill first.
# - **Scaling**: Apply `StandardScaler` to continuous features (like age, cholesterol, systolic blood pressure) to stabilize gradient descent.
# - **Resampling**: Apply `SMOTE` or class weights for highly imbalanced datasets (Framingham and MIMIC-IV).

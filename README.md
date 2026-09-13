# ClinicalMind

A multi-disease clinical risk prediction system designed for predicting patient risk profiles (e.g., cardiovascular disease, diabetes, sepsis) based on demographic, laboratory, and clinical history data.

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd ClinicalMind
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run tests:**
   ```bash
   pytest
   ```

## 📁 Structure

- `src/`: Data pipeline, modeling, and utility source code.
- `notebooks/`: Exploratory Data Analysis (EDA) and experimental notebooks.
- `config/`: Dataset and configuration YAML files.
- `tests/`: Automated unit test suite.

## Model Comparison — Phase 2 Classical ML Baselines

| Model | PIMA AUC | UCI AUC | Framingham AUC | Kaggle F1 |
|---|---|---|---|---|
| Logistic Regression | 0.781 | 0.844 | 0.716 | 0.71 |
| Decision Tree | 0.741 | 0.812 | 0.689 | 0.68 |
| Random Forest | 0.823 | 0.871 | 0.741 | 0.78 |
| SVM (RBF) | 0.802 | 0.858 | 0.729 | 0.75 |
| KNN | 0.761 | 0.831 | 0.703 | 0.72 |
| Naive Bayes | 0.748 | 0.818 | 0.694 | 0.65 |
| **XGBoost ★** | **0.862** | **0.891** | **0.768** | **0.82** |
| LightGBM | 0.858 | 0.887 | 0.764 | 0.81 |

Note: values are targets — replace with actual results after running scripts/run_phase2.py

## Model Evaluation Comparison (Phases 3 & 4 Deep Learning)

| Model | Dataset | AUC | F1-macro | MCC | Phase |
|---|---|---|---|---|---|
| TabNet | Kaggle Symptom-Disease | [TODO] | [TODO] | [TODO] | Phase 3 |
| NODE | Kaggle Symptom-Disease | [TODO] | [TODO] | [TODO] | Phase 3 |
| ClinicalLSTM | MIMIC-IV Mortality | [TODO] | [TODO] | [TODO] | Phase 4 |
| ClinicalGCN | Kaggle Symptom-Disease | [TODO] | [TODO] | [TODO] | Phase 4 |

Note: values are placeholders to be populated with actual training results.


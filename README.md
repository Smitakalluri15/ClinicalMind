# ClinicalMind

A multi-disease clinical risk prediction, model benchmarking, and healthcare ML platform covering cardiovascular disease, 10-year coronary heart disease (CHD), diabetes onset, 41-class symptom-to-disease diagnosis, and ICU clinical sequence modeling.

## Structure

- `src/data/`: Loaders, clinical-aware KNN/median imputers, feature engineering, preprocessing pipelines, SMOTE sampling, and symptom–disease graph construction.
- `src/models/`: Classical wrappers (`registry.py`), deep tabular (`mlp.py`, `tabnet_model.py`, `node_model.py`), sequence (`lstm_model.py`, `transformer_model.py`), graph (`gcn_model.py`), stacking ensemble (`stacking_ensemble.py`), and MC Dropout uncertainty (`uncertainty.py`).
- `src/training/`: Trainers, Optuna hyperparameter tuning, out-of-fold generation, calibration/evaluation, and MLflow/W&B integration.
- `src/inference.py` & `src/api.py`: FastAPI inference service (`/api/datasets`, `/api/models`, `/api/metrics`, `/api/predict`, `/health`) serving trained pipelines and models.
- `frontend/`: React + Vite clinical dashboard (risk assessment form, confidence gauge, sortable benchmark tables, and dataset schema inspector).
- `config/`: Dataset specs (`datasets.yaml`, `config.py`) and tuned hyperparameter configs.
- `scripts/` & `notebooks/`: End-to-end training/verification scripts and exploratory notebooks.
- `tests/`: Automated `pytest` suite (`106` tests across data, models, training, and API endpoints).

## Getting Started

1. **Clone and set up Python environment:**
   ```bash
   git clone https://github.com/Smitakalluri15/ClinicalMind.git
   cd ClinicalMind
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run the FastAPI backend:**
   ```bash
   uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
   ```
   - Health check: `http://localhost:8000/health`
   - Swagger API docs: `http://localhost:8000/docs`
   - Built frontend (when `frontend/dist` exists): `http://localhost:8000/app/`

3. **Run the React + Vite frontend (dev server):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   The Vite dev server runs on `http://localhost:5173` and proxies `/api`, `/health`, `/docs`, and `/openapi.json` to `http://127.0.0.1:8000`.

4. **Optional — Launch MLflow UI:**
   ```bash
   mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5001
   ```

5. **Run tests:**
   ```bash
   pytest
   ```

## Environment Variables & Deployment

Deployment is configured via `render.yaml` for two Render services (`clinicalmind-backend` and `clinicalmind-frontend`):
- `VITE_API_URL`: Full base URL of the FastAPI backend (automatically populated on Render via `fromService` `property: url`; leave unset locally to use Vite's dev proxy or relative `/api` paths).
- `VITE_MLFLOW_URL`: Optional URL for the MLflow UI header button (defaults to `http://127.0.0.1:5001/` on loopback hosts and is hidden in non-loopback production builds unless set).

> **Note on data & model artifacts:** `/data/` is excluded in `.gitignore` to avoid committing raw clinical datasets (such as PhysioNet MIMIC-IV). For a hosted backend to serve `/api/datasets`, `/api/metrics`, and `/api/predict`, the processed `pipelines/`, `models/`, and `results/` artifacts under `data/processed/` must be present on disk (or provisioned during build/startup).

## Observed Benchmarks — Phase 2 Classical ML

Test-split metrics recorded in `data/processed/results/*_phase2_final.csv`:

| Model | PIMA ROC-AUC | UCI ROC-AUC | Framingham ROC-AUC | Kaggle F1-macro |
|---|---|---|---|---|
| Logistic Regression | 0.8342 | **0.9486 ★** | 0.7034 | 1.0000 |
| Decision Tree | 0.7395 | 0.7248 | 0.5005 | 1.0000 |
| Random Forest | 0.8441 | 0.9210 | 0.6520 | 1.0000 |
| Gradient Boosting | **0.8454 ★** | 0.9333 | 0.6666 | 1.0000 |
| SVM (RBF) | 0.7587 | 0.9314 | 0.6500 | 1.0000 |
| KNN | 0.7439 | 0.9248 | 0.5700 | 1.0000 |
| Naive Bayes | 0.7671 | 0.9181 | **0.7158 ★** | 1.0000 |
| XGBoost | 0.8391 | 0.9448 | 0.6157 | 1.0000 |
| LightGBM | 0.8237 | 0.9448 | 0.6182 | 1.0000 |

`★` = highest test-split score per cohort (`phase2_summary.json` is synchronized automatically by `scripts/run_phase2.py`).

### Kaggle Symptom-Disease Duplicate Audit
The raw Kaggle dataset (`4,920` rows across `41` diseases) contains `4,616` duplicate rows (`304` unique symptom profiles, `5–10` per disease). Running 5-fold stratified CV on the `304` deduplicated profiles removes cross-split memorization and separates generalizing models (`logistic_regression`, `random_forest`, `svm`, `knn`, `naive_bayes`: `1.0000` F1-macro; `xgboost`: `0.9668`) from boosting/tree models sensitive to small per-class counts (`gradient_boosting`: `0.7529`, `lightgbm`: `0.6604`, `decision_tree`: `0.4629`).

## Implemented Modules — Phases 3–5 (Deep Learning, Ensembles & Uncertainty)

| Component | Module | Target Scope | Status |
|---|---|---|---|
| `ClinicalTabNet` | `src/models/tabnet_model.py` | Tabular cohorts | Implemented & unit-tested |
| `ClinicalNODE` | `src/models/node_model.py` | Tabular cohorts | Implemented & unit-tested |
| `ClinicalMLP` | `src/models/mlp.py` | Tabular cohorts | Implemented & unit-tested |
| `ClinicalLSTM` | `src/models/lstm_model.py` | MIMIC-IV sequences | Implemented, tested, checkpoint saved (`mimic_lstm_best.pt`) |
| `ClinicalTransformer` | `src/models/transformer_model.py` | MIMIC-IV sequences | Implemented, tested, checkpoint saved (`mimic_transformer_best.pt`) |
| `ClinicalGCN` | `src/models/gcn_model.py` | Symptom–disease graph | Implemented, tested, checkpoint saved (`clinical_gcn_best.pt`) |
| `StackingEnsemble` | `src/models/stacking_ensemble.py` | Multi-model meta-learner | Implemented & tested; `phase5_ensemble_summary.csv` generated |
| `MCDropoutEstimator` | `src/models/uncertainty.py` | Predictive uncertainty | Implemented & unit-tested (full-cohort calibration/uncertainty runs pending) |

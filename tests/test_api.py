from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_and_root():
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["service"] == "ClinicalMind API"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["ready"] is True


def test_models_datasets_and_metrics_endpoints():
    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    models_body = r_models.json()
    assert "best_classical" in models_body["available_models"]
    assert "xgboost" in models_body["available_models"]

    r_ds = client.get("/api/datasets")
    assert r_ds.status_code == 200
    datasets = {d["name"]: d for d in r_ds.json()["datasets"]}
    assert set(datasets.keys()) == {
        "pima_indians_diabetes",
        "uci_heart_disease",
        "framingham_heart_study",
        "kaggle_symptom_disease",
    }
    assert len(datasets["kaggle_symptom_disease"]["symptoms"]) == 131
    assert len(datasets["uci_heart_disease"]["fields"]) == 13

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    m = r_metrics.json()
    assert "pima_indians_diabetes" in m["phase2_summary"]
    assert len(m["phase2_by_dataset"]["uci_heart_disease"]) > 0
    assert len(m["phase5_ensemble_summary"]) > 0


def test_predict_binary_datasets():
    for preset_name, payload in [
        ("low", {"Pregnancies": 1, "Glucose": 89, "BloodPressure": 66, "SkinThickness": 23, "Insulin": 94, "BMI": 24.1, "DiabetesPedigreeFunction": 0.167, "Age": 23}),
        ("high", {"Pregnancies": 6, "Glucose": 168, "BloodPressure": 74, "SkinThickness": 35, "Insulin": 240, "BMI": 38.2, "DiabetesPedigreeFunction": 0.85, "Age": 51}),
    ]:
        res = client.post("/api/predict", json={
            "dataset_name": "pima_indians_diabetes",
            "model_name": "best_classical",
            "features": payload,
        })
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["status"] == "success"
        assert data["model_used"] == "gradient_boosting"
        assert data["prediction"] in {"Low Risk", "High Risk"}
        assert abs(sum(data["probabilities"].values()) - 1.0) < 0.01
        if preset_name == "high":
            assert data["prediction"] == "High Risk"

    res_uci = client.post("/api/predict", json={
        "dataset_name": "uci_heart_disease",
        "model_name": "random_forest",
        "features": {"age": 63, "sex": 1, "cp": 4, "trestbps": 152, "chol": 286, "fbs": 1, "restecg": 2, "thalach": 116, "exang": 1, "oldpeak": 2.8, "slope": 3, "ca": 2, "thal": 7},
    })
    assert res_uci.status_code == 200, res_uci.text
    assert res_uci.json()["model_used"] == "random_forest"

    res_fram = client.post("/api/predict", json={
        "dataset_name": "framingham_heart_study",
        "model_name": "best_classical",
        "features": {"male": 0, "age": 38, "education": 4, "currentSmoker": 0, "cigsPerDay": 0, "BPMeds": 0, "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0, "totChol": 185, "sysBP": 112, "diaBP": 72, "BMI": 22.8, "heartRate": 68, "glucose": 76},
    })
    assert res_fram.status_code == 200, res_fram.text
    assert res_fram.json()["prediction"] in {"Low Risk", "High Risk"}


def test_predict_kaggle_symptom_disease_and_validation():
    res = client.post("/api/predict", json={
        "dataset_name": "kaggle_symptom_disease",
        "model_name": "best_classical",
        "features": {"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"]},
    })
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["prediction"] == "Fungal infection"
    assert len(data["probabilities"]) == 5

    bad = client.post("/api/predict", json={
        "dataset_name": "unknown_dataset",
        "model_name": "best_classical",
        "features": {},
    })
    assert bad.status_code == 400

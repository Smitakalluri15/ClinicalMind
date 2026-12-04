import React, { useEffect, useMemo, useState } from "react";
import { API_BASE_URL, DATASET_LABELS, SAMPLE_PRESETS } from "../constants";

export default function PredictionPanel({ datasets, modelsInfo }) {
  const [selectedDataset, setSelectedDataset] = useState("uci_heart_disease");
  const [selectedModel, setSelectedModel] = useState("best_classical");
  const [formValues, setFormValues] = useState({});
  const [selectedSymptoms, setSelectedSymptoms] = useState([]);
  const [symptomSearch, setSymptomSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const currentDataset = useMemo(
    () => datasets.find((d) => d.name === selectedDataset) || null,
    [datasets, selectedDataset]
  );

  // Initialize defaults when switching datasets
  useEffect(() => {
    setResult(null);
    setError("");
    if (!currentDataset) return;

    if (currentDataset.name === "kaggle_symptom_disease") {
      setSelectedSymptoms(SAMPLE_PRESETS.kaggle_symptom_disease.fungal.symptoms);
      setSymptomSearch("");
    } else {
      const defaults = {};
      for (const field of currentDataset.fields || []) {
        defaults[field.name] = field.default ?? "";
      }
      setFormValues(defaults);
    }
  }, [currentDataset]);

  const filteredSymptoms = useMemo(() => {
    if (!currentDataset || !currentDataset.symptoms) return [];
    const q = symptomSearch.trim().toLowerCase();
    if (!q) return currentDataset.symptoms;
    return currentDataset.symptoms.filter((s) =>
      s.toLowerCase().replace(/_/g, " ").includes(q)
    );
  }, [currentDataset, symptomSearch]);

  const toggleSymptom = (symptom) => {
    setSelectedSymptoms((prev) =>
      prev.includes(symptom) ? prev.filter((item) => item !== symptom) : [...prev, symptom]
    );
  };

  const applyPreset = (presetKey) => {
    const presets = SAMPLE_PRESETS[selectedDataset];
    if (!presets || !presets[presetKey]) return;
    setResult(null);
    setError("");
    if (selectedDataset === "kaggle_symptom_disease") {
      setSelectedSymptoms(presets[presetKey].symptoms);
    } else {
      setFormValues({ ...presets[presetKey].values });
    }
  };

  const clearInputs = () => {
    setResult(null);
    setError("");
    if (selectedDataset === "kaggle_symptom_disease") {
      setSelectedSymptoms([]);
    } else {
      const empty = {};
      for (const field of currentDataset?.fields || []) {
        empty[field.name] = "";
      }
      setFormValues(empty);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");

    try {
      const features =
        selectedDataset === "kaggle_symptom_disease"
          ? { symptoms: selectedSymptoms }
          : Object.fromEntries(
              Object.entries(formValues)
                .filter(([, v]) => v !== "" && v !== null && v !== undefined)
                .map(([k, v]) => [k, Number(v)])
            );

      if (selectedDataset === "kaggle_symptom_disease" && selectedSymptoms.length === 0) {
        setError("Please select at least one symptom before running diagnosis prediction.");
        setLoading(false);
        return;
      }

      const resp = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_name: selectedDataset,
          model_name: selectedModel,
          features,
        }),
      });

      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.detail || `Prediction request failed (${resp.status})`);
      }
      setResult(payload);
    } catch (err) {
      setError(err.message || "Unable to complete prediction.");
    } finally {
      setLoading(false);
    }
  };

  const availableModels = modelsInfo?.available_models || ["best_classical"];
  const bestForDataset = modelsInfo?.best_saved_models?.[selectedDataset];

  const bannerVariant =
    !result
      ? "info"
      : result.prediction === "High Risk"
        ? "high"
        : result.prediction === "Low Risk"
          ? "low"
          : "info";

  return (
    <div className="panel-grid">
      <section className="card" aria-labelledby="predict-form-heading">
        <h2 id="predict-form-heading" className="card-title">
          Patient Clinical Assessment
        </h2>
        <p className="card-subtitle">
          Select a cohort and model, enter clinical measurements (blank numeric fields are imputed automatically), and run live inference.
        </p>

        <form onSubmit={handleSubmit} aria-labelledby="predict-form-heading">
          <div className="controls-row">
            <div className="field">
              <label htmlFor="dataset-select">Clinical Cohort / Dataset</label>
              <select
                id="dataset-select"
                name="dataset_name"
                value={selectedDataset}
                onChange={(e) => setSelectedDataset(e.target.value)}
              >
                {datasets.map((ds) => (
                  <option key={ds.name} value={ds.name}>
                    {DATASET_LABELS[ds.name] || ds.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="model-select">
                Inference Model{" "}
                {bestForDataset && (
                  <span className="field-unit">(Best saved: {bestForDataset})</span>
                )}
              </label>
              <select
                id="model-select"
                name="model_name"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
              >
                {availableModels.map((m) => (
                  <option key={m} value={m}>
                    {m === "best_classical"
                      ? `Best Saved (${bestForDataset || "auto"})`
                      : m}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="preset-bar" aria-label="Sample patient presets">
            {Object.entries(SAMPLE_PRESETS[selectedDataset] || {}).map(([key, preset]) => (
              <button
                key={key}
                type="button"
                className="btn btn-secondary"
                onClick={() => applyPreset(key)}
              >
                {preset.label}
              </button>
            ))}
            <button type="button" className="btn btn-secondary" onClick={clearInputs}>
              Clear Fields
            </button>
          </div>

          {selectedDataset === "kaggle_symptom_disease" ? (
            <fieldset className="clinical-group symptom-picker">
              <legend>
                Reported Symptoms ({selectedSymptoms.length} selected)
              </legend>
              <div className="field">
                <label htmlFor="symptom-search">Filter symptoms</label>
                <input
                  id="symptom-search"
                  type="search"
                  name="symptom_search"
                  value={symptomSearch}
                  onChange={(e) => setSymptomSearch(e.target.value)}
                  placeholder="Type a symptom (e.g. fever, rash, cough, headache)"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                />
              </div>

              {selectedSymptoms.length > 0 && (
                <div className="selected-chips" aria-label="Selected symptoms">
                  {selectedSymptoms.map((s) => (
                    <span key={s} className="chip">
                      {s.replace(/_/g, " ")}
                      <button
                        type="button"
                        onClick={() => toggleSymptom(s)}
                        aria-label={`Remove ${s.replace(/_/g, " ")}`}
                        style={{
                          background: "transparent",
                          border: "none",
                          color: "inherit",
                          cursor: "pointer",
                          fontWeight: 700,
                          padding: 0,
                        }}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}

              <div className="symptom-grid">
                {filteredSymptoms.map((sym) => (
                  <label key={sym} className="symptom-option">
                    <input
                      type="checkbox"
                      name="symptoms"
                      value={sym}
                      checked={selectedSymptoms.includes(sym)}
                      onChange={() => toggleSymptom(sym)}
                    />
                    <span>{sym.replace(/_/g, " ")}</span>
                  </label>
                ))}
              </div>
            </fieldset>
          ) : (
            <fieldset className="clinical-group">
              <legend>Clinical Measurements & Risk Factors</legend>
              <div className="fields-grid">
                {(currentDataset?.fields || []).map((field) => (
                  <div className="field" key={field.name}>
                    <label htmlFor={`input-${field.name}`}>
                      {field.label}{" "}
                      {field.unit && <span className="field-unit">({field.unit})</span>}
                    </label>
                    {field.type === "select" ? (
                      <select
                        id={`input-${field.name}`}
                        name={field.name}
                        value={formValues[field.name] ?? ""}
                        onChange={(e) =>
                          setFormValues((prev) => ({
                            ...prev,
                            [field.name]: e.target.value,
                          }))
                        }
                      >
                        <option value="">Auto-impute (missing)</option>
                        {field.options.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id={`input-${field.name}`}
                        name={field.name}
                        type="number"
                        step={field.step ?? "any"}
                        min={field.min}
                        max={field.max}
                        value={formValues[field.name] ?? ""}
                        onChange={(e) =>
                          setFormValues((prev) => ({
                            ...prev,
                            [field.name]: e.target.value,
                          }))
                        }
                      />
                    )}
                  </div>
                ))}
              </div>
            </fieldset>
          )}

          {error && (
            <div className="error-box" role="alert">
              {error}
            </div>
          )}

          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Running Inference..." : "Run Clinical Prediction"}
          </button>
        </form>
      </section>

      <aside className="card" aria-labelledby="prediction-output-heading">
        <h2 id="prediction-output-heading" className="card-title">
          Inference Output
        </h2>
        <p className="card-subtitle">
          Real-time classification probabilities and feature attributions from the saved preprocessing pipeline & model.
        </p>

        <div role="status" aria-live="polite">
          {!result ? (
            <div className="result-banner info">
              <div className="result-label">Ready</div>
              <div className="result-value">Awaiting Input</div>
              <div className="result-meta">
                Click "Run Clinical Prediction" to evaluate this patient profile against the trained ClinicalMind pipeline.
              </div>
            </div>
          ) : (
            <>
              <div className={`result-banner ${bannerVariant}`}>
                <div className="result-label">
                  {result.prediction === "High Risk"
                    ? "Alert: Elevated Risk"
                    : result.prediction === "Low Risk"
                      ? "Assessment: Low Risk"
                      : "Top Predicted Condition"}
                </div>
                <div className="result-value">{result.prediction}</div>
                <div className="result-meta">
                  Model executed: <strong>{result.model_used}</strong> · Confidence:{" "}
                  <strong>{((result.confidence || 0) * 100).toFixed(1)}%</strong>
                </div>
              </div>

              {result.probabilities && (
                <div style={{ marginBlockEnd: "1.25rem" }}>
                  <h3 style={{ fontSize: "0.95rem", margin: "0 0 0.65rem" }}>
                    {selectedDataset === "kaggle_symptom_disease"
                      ? "Top-5 Differential Probabilities"
                      : "Class Probability Distribution"}
                  </h3>
                  <div className="bar-list">
                    {Object.entries(result.probabilities).map(([label, prob]) => {
                      const pct = Math.max(0, Math.min(100, prob * 100));
                      const tone =
                        label === "High Risk" ? "high" : label === "Low Risk" ? "low" : "";
                      return (
                        <div key={label}>
                          <div className="bar-row-header">
                            <span>{label}</span>
                            <span>{pct.toFixed(1)}%</span>
                          </div>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${tone}`}
                              style={{ inlineSize: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {result.top_features && result.top_features.length > 0 && (
                <div>
                  <h3 style={{ fontSize: "0.95rem", margin: "0 0 0.65rem" }}>
                    {selectedDataset === "kaggle_symptom_disease"
                      ? "Active Input Symptoms"
                      : "Top Model Feature Importances"}
                  </h3>
                  <div className="bar-list">
                    {(() => {
                      const maxImp = Math.max(
                        ...result.top_features.map((f) => f.importance || 0),
                        1e-9
                      );
                      return result.top_features.map((item) => {
                        const pct = Math.min(100, (item.importance / maxImp) * 100);
                        return (
                          <div key={item.feature}>
                            <div className="bar-row-header">
                              <span>{item.feature.replace(/_/g, " ")}</span>
                              <span>{item.importance.toFixed(3)}</span>
                            </div>
                            <div className="bar-track">
                              <div className="bar-fill" style={{ inlineSize: `${pct}%` }} />
                            </div>
                          </div>
                        );
                      });
                    })()}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </aside>
    </div>
  );
}

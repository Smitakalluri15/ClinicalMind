import React, { useEffect, useMemo, useState } from "react";
import { API_BASE_URL, DATASET_LABELS, SAMPLE_PRESETS } from "../constants";

function RiskGauge({ value, tone }) {
  const pct = Math.max(0, Math.min(100, (value || 0) * 100));
  const r = 32;
  const circumference = 2 * Math.PI * r;
  const offset = circumference - (pct / 100) * circumference;
  const strokeColor =
    tone === "high" ? "#e11d48" : tone === "low" ? "#10b981" : "#0284c7";

  return (
    <div className="gauge-wrap" aria-hidden="true">
      <svg width="78" height="78" viewBox="0 0 78 78">
        <circle
          cx="39"
          cy="39"
          r={r}
          fill="none"
          stroke="currentColor"
          strokeOpacity="0.15"
          strokeWidth="7"
        />
        <circle
          cx="39"
          cy="39"
          r={r}
          fill="none"
          stroke={strokeColor}
          strokeWidth="7"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform="rotate(-90 39 39)"
        />
      </svg>
      <span className="gauge-text">{pct.toFixed(0)}%</span>
    </div>
  );
}

export default function PredictionPanel({ datasets, modelsInfo }) {
  const [selectedDataset, setSelectedDataset] = useState("uci_heart_disease");
  const [selectedModel, setSelectedModel] = useState("best_classical");
  const [formValues, setFormValues] = useState({});
  const [selectedSymptoms, setSelectedSymptoms] = useState([]);
  const [symptomSearch, setSymptomSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  const currentDataset = useMemo(
    () => datasets.find((d) => d.name === selectedDataset) || null,
    [datasets, selectedDataset]
  );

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
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
          payload,
        },
        ...prev.slice(0, 5),
      ]);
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
          : "multi";

  const gaugeScore =
    result && result.probabilities && result.prediction in result.probabilities
      ? result.probabilities[result.prediction]
      : result?.confidence || 0;

  return (
    <div className="workspace-grid">
      <section className="card" aria-labelledby="predict-form-heading">
        <h2 id="predict-form-heading" className="card-title">
          Patient Clinical Assessment
        </h2>
        <p className="card-desc">
          Choose a clinical cohort and model. Blank numeric inputs are imputed automatically using the cohort's fitted KNN/Median pipeline.
        </p>

        <div className="cohort-switcher" role="group" aria-label="Select clinical cohort">
          {datasets.map((ds) => {
            const active = ds.name === selectedDataset;
            return (
              <button
                key={ds.name}
                type="button"
                className="cohort-pill"
                aria-pressed={active}
                onClick={() => setSelectedDataset(ds.name)}
              >
                <span className="cohort-pill-title">
                  {DATASET_LABELS[ds.name] || ds.name}
                </span>
                <span className="cohort-pill-meta">
                  {ds.task_type === "multiclass" ? "41 classes" : "Binary risk"} ·{" "}
                  {ds.best_metrics?.auc ? `AUC ${ds.best_metrics.auc.toFixed(3)}` : `${ds.n_features} features`}
                </span>
              </button>
            );
          })}
        </div>

        <form onSubmit={handleSubmit} aria-labelledby="predict-form-heading">
          <div className="controls-row">
            <div className="field">
              <label htmlFor="model-select">
                <span>Inference Model</span>
                {bestForDataset && (
                  <span className="field-unit">Recommended: {bestForDataset}</span>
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
            <span className="preset-label">Quick Presets:</span>
            {Object.entries(SAMPLE_PRESETS[selectedDataset] || {}).map(([key, preset]) => (
              <button
                key={key}
                type="button"
                className="btn btn-sm"
                onClick={() => applyPreset(key)}
              >
                {preset.label}
              </button>
            ))}
            <button type="button" className="btn btn-sm" onClick={clearInputs}>
              Clear All
            </button>
          </div>

          {selectedDataset === "kaggle_symptom_disease" ? (
            <fieldset className="fieldset-group">
              <legend>
                Reported Symptoms ({selectedSymptoms.length} selected)
              </legend>
              <search>
                <div className="field">
                  <label htmlFor="symptom-search">Filter 131 clinical symptoms</label>
                  <input
                    id="symptom-search"
                    type="search"
                    name="symptom_search"
                    value={symptomSearch}
                    onChange={(e) => setSymptomSearch(e.target.value)}
                    placeholder="Search e.g. fever, itching, headache, cough..."
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                  />
                </div>
              </search>

              {selectedSymptoms.length > 0 && (
                <div className="chips-row" aria-label="Selected symptoms">
                  {selectedSymptoms.map((s) => (
                    <button
                      key={s}
                      type="button"
                      className="chip"
                      onClick={() => toggleSymptom(s)}
                      aria-label={`Remove ${s.replace(/_/g, " ")}`}
                    >
                      <span>{s.replace(/_/g, " ")}</span>
                      <span aria-hidden="true">×</span>
                    </button>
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
            <fieldset className="fieldset-group">
              <legend>Clinical Measurements &amp; Risk Factors</legend>
              <div className="form-grid">
                {(currentDataset?.fields || []).map((field) => (
                  <div className="field" key={field.name}>
                    <label htmlFor={`input-${field.name}`}>
                      <span>{field.label}</span>
                      {field.unit && <span className="field-unit">{field.unit}</span>}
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
                        placeholder="Auto-impute"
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
            {loading ? "Running Clinical Pipeline..." : "Run Clinical Prediction"}
          </button>
        </form>
      </section>

      <aside className="card sticky-aside" aria-labelledby="prediction-output-heading">
        <h2 id="prediction-output-heading" className="card-title">
          Inference Output
        </h2>
        <p className="card-desc">
          Live risk stratification, calibrated class probabilities, and key model drivers.
        </p>

        <div role="status" aria-live="polite">
          {!result ? (
            <div className="result-banner info">
              <div>
                <div className="result-kicker">Ready for Assessment</div>
                <div className="result-verdict">Awaiting Input</div>
                <div className="result-meta">
                  Pick a preset or enter patient measurements, then submit to run live inference.
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className={`result-banner ${bannerVariant}`}>
                <div>
                  <div className="result-kicker">
                    {result.prediction === "High Risk"
                      ? "Alert · Elevated Clinical Risk"
                      : result.prediction === "Low Risk"
                        ? "Assessment · Low Risk Profile"
                        : "Top Predicted Diagnosis"}
                  </div>
                  <div className="result-verdict">{result.prediction}</div>
                  <div className="result-meta">
                    Model: <strong>{result.model_used}</strong> · Cohort:{" "}
                    <strong>{DATASET_LABELS[result.dataset_name] || result.dataset_name}</strong>
                  </div>
                </div>
                <RiskGauge value={gaugeScore} tone={bannerVariant} />
              </div>

              {result.probabilities && (
                <div>
                  <h3 className="section-subheading">
                    {result.dataset_name === "kaggle_symptom_disease"
                      ? "Top-5 Differential Probabilities"
                      : "Class Probability Distribution"}
                  </h3>
                  <div className="prob-list">
                    {Object.entries(result.probabilities).map(([label, prob]) => {
                      const pct = Math.max(0, Math.min(100, prob * 100));
                      const tone =
                        label === "High Risk" ? "high" : label === "Low Risk" ? "low" : "";
                      return (
                        <div key={label}>
                          <div className="prob-header">
                            <span>{label}</span>
                            <span>{pct.toFixed(1)}%</span>
                          </div>
                          <div className="prob-track">
                            <div
                              className={`prob-fill ${tone}`}
                              style={{ width: `${pct}%` }}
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
                  <h3 className="section-subheading">
                    {result.dataset_name === "kaggle_symptom_disease"
                      ? "Active Input Symptoms"
                      : "Top Model Feature Importances"}
                  </h3>
                  <div className="prob-list" style={{ marginBlockEnd: 0 }}>
                    {(() => {
                      const maxImp = Math.max(
                        ...result.top_features.map((f) => f.importance || 0),
                        1e-9
                      );
                      return result.top_features.map((item) => {
                        const pct = Math.min(100, (item.importance / maxImp) * 100);
                        return (
                          <div key={item.feature}>
                            <div className="prob-header">
                              <span>{item.feature.replace(/_/g, " ")}</span>
                              <span>{item.importance.toFixed(3)}</span>
                            </div>
                            <div className="prob-track">
                              <div className="prob-fill" style={{ width: `${pct}%` }} />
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

        {history.length > 0 && (
          <div className="history-list" aria-label="Recent session predictions">
            <h3 className="section-subheading" style={{ marginBlockEnd: "0.25rem" }}>
              Recent Session Assessments
            </h3>
            {history.map((entry) => (
              <button
                key={entry.id}
                type="button"
                className="history-item"
                onClick={() => setResult(entry.payload)}
              >
                <span>
                  <strong>{entry.payload.prediction}</strong> ·{" "}
                  {DATASET_LABELS[entry.payload.dataset_name] || entry.payload.dataset_name}
                </span>
                <span className="field-unit">
                  {((entry.payload.confidence || 0) * 100).toFixed(0)}% · {entry.time}
                </span>
              </button>
            ))}
          </div>
        )}
      </aside>
    </div>
  );
}

import React, { useEffect, useMemo, useState } from "react";
import { API_BASE_URL, API_DOCS_URL, MLFLOW_UI_URL } from "./constants";
import PredictionPanel from "./components/PredictionPanel";
import MetricsPanel from "./components/MetricsPanel";
import DatasetsPanel from "./components/DatasetsPanel";

const TABS = [
  { id: "predict", label: "Risk Prediction" },
  { id: "metrics", label: "Model Benchmarks" },
  { id: "datasets", label: "Datasets & Pipelines" },
];

function getSystemScheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getEffectiveScheme(stored) {
  return stored === "light" || stored === "dark" ? stored : getSystemScheme();
}

export default function App() {
  const [activeTab, setActiveTab] = useState("predict");
  const [apiOnline, setApiOnline] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [modelsInfo, setModelsInfo] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [storedScheme, setStoredScheme] = useState(() => {
    try {
      return localStorage.getItem("color-scheme");
    } catch {
      return null;
    }
  });
  const [effectiveScheme, setEffectiveScheme] = useState(() => getEffectiveScheme(storedScheme));

  useEffect(() => {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.content = storedScheme === "light" || storedScheme === "dark" ? storedScheme : "light dark";
    }
    setEffectiveScheme(getEffectiveScheme(storedScheme));
  }, [storedScheme]);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onSystemChange = () => setEffectiveScheme(getEffectiveScheme(storedScheme));
    const onStorage = (e) => {
      if (e.key === "color-scheme") {
        setStoredScheme(e.newValue);
      }
    };
    mq.addEventListener("change", onSystemChange);
    window.addEventListener("storage", onStorage);
    return () => {
      mq.removeEventListener("change", onSystemChange);
      window.removeEventListener("storage", onStorage);
    };
  }, [storedScheme]);

  const toggleColorScheme = () => {
    const target = effectiveScheme === "dark" ? "light" : "dark";
    const system = getSystemScheme();
    try {
      if (target === system) {
        localStorage.removeItem("color-scheme");
        setStoredScheme(null);
      } else {
        localStorage.setItem("color-scheme", target);
        setStoredScheme(target);
      }
    } catch {
      setStoredScheme(target === system ? null : target);
    }
  };

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      try {
        const [healthRes, dsRes, modelsRes, metricsRes] = await Promise.all([
          fetch(`${API_BASE_URL}/health`),
          fetch(`${API_BASE_URL}/api/datasets`),
          fetch(`${API_BASE_URL}/api/models`),
          fetch(`${API_BASE_URL}/api/metrics`),
        ]);
        if (!healthRes.ok || !dsRes.ok || !modelsRes.ok || !metricsRes.ok) {
          throw new Error("ClinicalMind backend returned an unexpected response.");
        }
        const [dsData, modelsData, metricsData] = await Promise.all([
          dsRes.json(),
          modelsRes.json(),
          metricsRes.json(),
        ]);
        if (!cancelled) {
          setApiOnline(true);
          setDatasets(dsData.datasets || []);
          setModelsInfo(modelsData);
          setMetrics(metricsData);
        }
      } catch (err) {
        if (!cancelled) {
          setApiOnline(false);
          setLoadError(
            err.message || "Cannot reach ClinicalMind FastAPI backend."
          );
        }
      }
    }
    bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  const kpiStats = useMemo(() => {
    const totalSamples = datasets.reduce((acc, d) => acc + (d.n_rows || 0), 0);
    const aucs = datasets
      .map((d) => d.best_metrics?.auc)
      .filter((v) => typeof v === "number");
    const peakAuc = aucs.length ? Math.max(...aucs) : null;
    const modelCount = Math.max(0, (modelsInfo?.available_models?.length || 1) - 1);
    return { totalSamples, peakAuc, modelCount };
  }, [datasets, modelsInfo]);

  const handleTabKeyDown = (e, idx) => {
    if (e.key === "ArrowRight") {
      const next = TABS[(idx + 1) % TABS.length];
      setActiveTab(next.id);
      document.getElementById(`tab-${next.id}`)?.focus();
    } else if (e.key === "ArrowLeft") {
      const prev = TABS[(idx - 1 + TABS.length) % TABS.length];
      setActiveTab(prev.id);
      document.getElementById(`tab-${prev.id}`)?.focus();
    }
  };

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              CM
            </div>
            <div>
              <h1 className="brand-title">ClinicalMind</h1>
              <p className="brand-subtitle">
                Multi-Disease Clinical Risk Prediction &amp; Benchmarking
              </p>
            </div>
          </div>

          <div className="header-meta">
            <div
              className={`status-pill ${
                apiOnline === true ? "ok" : apiOnline === false ? "err" : ""
              }`}
              aria-live="polite"
            >
              <span className="status-dot" aria-hidden="true" />
              <span>
                {apiOnline === true
                  ? "FastAPI Inference Online"
                  : apiOnline === false
                    ? "Backend Offline"
                    : "Connecting..."}
              </span>
            </div>

            <a
              className="ext-link"
              href={API_DOCS_URL}
              target="_blank"
              rel="noopener noreferrer"
            >
              API Docs
            </a>
            {MLFLOW_UI_URL && (
              <a
                className="ext-link"
                href={MLFLOW_UI_URL}
                target="_blank"
                rel="noopener noreferrer"
              >
                MLflow UI
              </a>
            )}
            <button
              type="button"
              className="theme-toggle"
              onClick={toggleColorScheme}
              aria-label={
                effectiveScheme === "dark" ? "Switch to light theme" : "Switch to dark theme"
              }
            >
              <span aria-hidden="true">{effectiveScheme === "dark" ? "☀" : "☾"}</span>
              <span>{effectiveScheme === "dark" ? "Light" : "Dark"}</span>
            </button>
          </div>
        </div>

        <nav aria-label="Workspace views">
          <div className="tablist-bar" role="tablist" aria-label="ClinicalMind workspace">
            {TABS.map((tab, idx) => (
              <button
                key={tab.id}
                id={`tab-${tab.id}`}
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={activeTab === tab.id}
                tabIndex={activeTab === tab.id ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </nav>
      </header>

      <main className="main-container">
        {datasets.length > 0 && (
          <section className="kpi-strip" aria-label="System overview">
            <div className="kpi-card">
              <span className="kpi-label">Active Cohorts</span>
              <span className="kpi-value">{datasets.length}</span>
              <span className="kpi-sub">
                {kpiStats.totalSamples.toLocaleString()} total clinical records
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Registered Classifiers</span>
              <span className="kpi-value">{kpiStats.modelCount}</span>
              <span className="kpi-sub">Classical, Boosting &amp; Tuned Pipelines</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Peak Test ROC-AUC</span>
              <span className="kpi-value">
                {kpiStats.peakAuc !== null ? kpiStats.peakAuc.toFixed(3) : "—"}
              </span>
              <span className="kpi-sub">Evaluated on held-out test splits</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Missing Data Handling</span>
              <span className="kpi-value">KNN + Median</span>
              <span className="kpi-sub">Live clinical-aware imputation</span>
            </div>
          </section>
        )}

        {loadError && (
          <div className="error-box" role="alert">
            {loadError}
          </div>
        )}

        <div
          role="tabpanel"
          aria-labelledby="tab-predict"
          hidden={activeTab !== "predict"}
        >
          {datasets.length > 0 && (
            <PredictionPanel datasets={datasets} modelsInfo={modelsInfo} />
          )}
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-metrics"
          hidden={activeTab !== "metrics"}
        >
          {metrics && <MetricsPanel metrics={metrics} />}
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-datasets"
          hidden={activeTab !== "datasets"}
        >
          {datasets.length > 0 && <DatasetsPanel datasets={datasets} />}
        </div>
      </main>

      <footer className="site-footer">
        ClinicalMind · Clinical Risk Prediction &amp; Benchmarking Platform · For research and decision-support prototyping only
      </footer>
    </div>
  );
}

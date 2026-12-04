import React, { useEffect, useState } from "react";
import { API_BASE_URL } from "./constants";
import PredictionPanel from "./components/PredictionPanel";
import MetricsPanel from "./components/MetricsPanel";
import DatasetsPanel from "./components/DatasetsPanel";

const TABS = [
  { id: "predict", label: "Risk Prediction" },
  { id: "metrics", label: "Model Benchmarks" },
  { id: "datasets", label: "Datasets & Pipelines" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("predict");
  const [apiOnline, setApiOnline] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [modelsInfo, setModelsInfo] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loadError, setLoadError] = useState("");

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
            err.message || "Cannot reach ClinicalMind FastAPI backend on port 8000."
          );
        }
      }
    }
    bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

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
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            CM
          </div>
          <div>
            <h1>ClinicalMind</h1>
            <p>Multi-Disease Clinical Risk Prediction &amp; Benchmarking</p>
          </div>
        </div>

        <div className="status-pill" aria-live="polite">
          <span
            className={`status-dot ${
              apiOnline === true ? "online" : apiOnline === false ? "offline" : ""
            }`}
            aria-hidden="true"
          />
          <span>
            {apiOnline === true
              ? "FastAPI Inference Online"
              : apiOnline === false
                ? "Backend Offline"
                : "Connecting to API..."}
          </span>
        </div>
      </header>

      <div className="tablist" role="tablist" aria-label="ClinicalMind workspace">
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

      {loadError && (
        <div className="error-box" role="alert">
          {loadError}
        </div>
      )}

      <main>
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
    </div>
  );
}

import React, { useMemo, useState } from "react";
import { DATASET_LABELS } from "../constants";

export default function MetricsPanel({ metrics }) {
  const datasets = Object.keys(metrics?.phase2_by_dataset || {});
  const [activeDataset, setActiveDataset] = useState(datasets[0] || "uci_heart_disease");

  const rows = useMemo(() => {
    const list = metrics?.phase2_by_dataset?.[activeDataset] || [];
    return [...list].sort((a, b) => b.auc - a.auc);
  }, [metrics, activeDataset]);

  const bestModelName = rows[0]?.model;
  const ensembleRows = metrics?.phase5_ensemble_summary || [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      <section className="card" aria-labelledby="benchmark-heading">
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "1rem",
            marginBlockEnd: "1rem",
          }}
        >
          <div>
            <h2 id="benchmark-heading" className="card-title">
              Phase 2 Classical Model Benchmarks
            </h2>
            <p className="card-subtitle" style={{ marginBlockEnd: 0 }}>
              Test-split ROC-AUC, F1-Macro, MCC, Precision, and Recall across all 9 model families.
            </p>
          </div>
          <div className="field" style={{ minInlineSize: "260px" }}>
            <label htmlFor="metrics-dataset-select">Filter Cohort</label>
            <select
              id="metrics-dataset-select"
              value={activeDataset}
              onChange={(e) => setActiveDataset(e.target.value)}
            >
              {datasets.map((ds) => (
                <option key={ds} value={ds}>
                  {DATASET_LABELS[ds] || ds}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="phase2-table-caption"
          className="table-wrapper"
        >
          <table className="metrics-table">
            <caption id="phase2-table-caption">
              {DATASET_LABELS[activeDataset] || activeDataset} — Test Evaluation Metrics
            </caption>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">F1-Macro</th>
                <th scope="col">MCC</th>
                <th scope="col">Precision</th>
                <th scope="col">Recall</th>
                <th scope="col">Avg Precision</th>
                <th scope="col">Fit Time (s)</th>
                <th scope="col">Tuned</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const isBest = r.model === bestModelName;
                return (
                  <tr key={r.model} className={isBest ? "best-row" : ""}>
                    <th scope="row">
                      {r.model}{" "}
                      {isBest && <span className="badge">Best</span>}
                    </th>
                    <td>{r.auc.toFixed(4)}</td>
                    <td>{r.f1_macro.toFixed(4)}</td>
                    <td>{r.mcc.toFixed(4)}</td>
                    <td>{r.precision.toFixed(4)}</td>
                    <td>{r.recall.toFixed(4)}</td>
                    <td>{r.avg_precision.toFixed(4)}</td>
                    <td>{r.fit_time.toFixed(3)}</td>
                    <td>{r.is_tuned ? "Yes" : "Baseline"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {ensembleRows.length > 0 && (
        <section className="card" aria-labelledby="ensemble-heading">
          <h2 id="ensemble-heading" className="card-title">
            Phase 5 Stacking Ensemble Summary
          </h2>
          <p className="card-subtitle">
            Comparison of best Level-0 OOF model against the meta-learner stacking ensemble.
          </p>
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="phase5-table-caption"
            className="table-wrapper"
          >
            <table className="metrics-table">
              <caption id="phase5-table-caption">
                Stacking Ensemble Out-of-Fold & Meta-Learner Results
              </caption>
              <thead>
                <tr>
                  <th scope="col">Dataset</th>
                  <th scope="col">Best Level-0</th>
                  <th scope="col">Best L0 AUC</th>
                  <th scope="col">Ensemble AUC</th>
                  <th scope="col">Meta-Learner</th>
                  <th scope="col">Improvement</th>
                </tr>
              </thead>
              <tbody>
                {ensembleRows.map((row) => (
                  <tr key={row.Dataset}>
                    <th scope="row">{DATASET_LABELS[row.Dataset] || row.Dataset}</th>
                    <td>{row["Best Level-0"]}</td>
                    <td>{Number(row["Best L0 AUC"]).toFixed(4)}</td>
                    <td>{Number(row["Ensemble AUC"]).toFixed(4)}</td>
                    <td>{row["Meta-Learner"]}</td>
                    <td>+{Number(row.Improvement).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

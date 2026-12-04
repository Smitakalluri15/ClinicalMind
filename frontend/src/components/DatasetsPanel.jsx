import React from "react";
import { DATASET_LABELS } from "../constants";

export default function DatasetsPanel({ datasets }) {
  return (
    <div className="dataset-cards">
      {datasets.map((ds) => {
        const schemaItems =
          ds.symptoms && ds.symptoms.length > 0
            ? ds.symptoms
            : (ds.fields || []).map((f) => f.name);

        return (
          <article key={ds.name} className="card">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.5rem",
                marginBlockEnd: "0.45rem",
              }}
            >
              <h2 className="card-title" style={{ margin: 0 }}>
                {DATASET_LABELS[ds.name] || ds.name}
              </h2>
              <span className="badge">{ds.task_type}</span>
            </div>
            <p className="card-desc" style={{ marginBlockEnd: "0.85rem" }}>
              {ds.description}
            </p>

            <div className="stat-grid">
              <div className="stat-box">
                <div className="k">Samples</div>
                <div className="v">{ds.n_rows?.toLocaleString() ?? "—"}</div>
              </div>
              <div className="stat-box">
                <div className="k">Raw Features</div>
                <div className="v">{ds.n_features}</div>
              </div>
              <div className="stat-box">
                <div className="k">Best Saved Model</div>
                <div className="v" style={{ fontSize: "0.86rem" }}>
                  {ds.best_saved_model || "—"}
                </div>
              </div>
              <div className="stat-box">
                <div className="k">Test ROC-AUC</div>
                <div className="v">
                  {ds.best_metrics?.auc !== undefined ? ds.best_metrics.auc.toFixed(4) : "—"}
                </div>
              </div>
            </div>

            <div style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>
              Target column: <code>{ds.target_column || "target"}</code>
            </div>

            {schemaItems.length > 0 && (
              <details className="schema-details">
                <summary>Inspect {schemaItems.length} raw input features</summary>
                <div className="schema-tags">
                  {schemaItems.map((col) => (
                    <span key={col} className="schema-tag">
                      {col}
                    </span>
                  ))}
                </div>
              </details>
            )}
          </article>
        );
      })}
    </div>
  );
}

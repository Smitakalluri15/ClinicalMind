import React, { useMemo, useState } from "react";
import { DATASET_LABELS } from "../constants";

const COLUMNS = [
  { key: "model", label: "Model", type: "text" },
  { key: "auc", label: "ROC-AUC", type: "number" },
  { key: "f1_macro", label: "F1-Macro", type: "number" },
  { key: "mcc", label: "MCC", type: "number" },
  { key: "precision", label: "Precision", type: "number" },
  { key: "recall", label: "Recall", type: "number" },
  { key: "avg_precision", label: "Avg Precision", type: "number" },
  { key: "fit_time", label: "Fit Time (s)", type: "number" },
  { key: "is_tuned", label: "Tuned", type: "text" },
];

export default function MetricsPanel({ metrics }) {
  const datasets = Object.keys(metrics?.phase2_by_dataset || {});
  const [activeDataset, setActiveDataset] = useState(datasets[0] || "uci_heart_disease");
  const [sortKey, setSortKey] = useState("auc");
  const [sortDir, setSortDir] = useState("descending");
  const [sortAnnouncement, setSortAnnouncement] = useState("");

  const rawRows = metrics?.phase2_by_dataset?.[activeDataset] || [];

  const bestModelName = useMemo(() => {
    if (!rawRows.length) return null;
    return [...rawRows].sort((a, b) => b.auc - a.auc)[0]?.model;
  }, [rawRows]);

  const sortedRows = useMemo(() => {
    const col = COLUMNS.find((c) => c.key === sortKey) || COLUMNS[1];
    const factor = sortDir === "ascending" ? 1 : -1;
    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

    return [...rawRows].sort((a, b) => {
      if (col.type === "number") {
        return factor * ((Number(a[sortKey]) || 0) - (Number(b[sortKey]) || 0));
      }
      return factor * collator.compare(String(a[sortKey]), String(b[sortKey]));
    });
  }, [rawRows, sortKey, sortDir]);

  const aucChartRows = useMemo(
    () => [...rawRows].sort((a, b) => b.auc - a.auc),
    [rawRows]
  );

  const handleSort = (col) => {
    const nextDir =
      sortKey === col.key && sortDir === "descending" ? "ascending" : "descending";
    setSortKey(col.key);
    setSortDir(nextDir);
    setSortAnnouncement(`Sorted by ${col.label}, ${nextDir}, ${rawRows.length} rows`);
  };

  const ensembleRows = metrics?.phase5_ensemble_summary || [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.4rem" }}>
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
            <p className="card-desc" style={{ marginBlockEnd: 0 }}>
              Held-out test ROC-AUC, F1-Macro, MCC, Precision, and Recall across all 9 trained model families.
            </p>
          </div>
          <div className="field" style={{ minInlineSize: "260px" }}>
            <label htmlFor="metrics-dataset-select">Filter Clinical Cohort</label>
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

        {aucChartRows.length > 0 && (
          <div className="chart-grid" aria-label="ROC-AUC visual comparison">
            <h3 className="section-subheading" style={{ marginBlockEnd: "0.25rem" }}>
              ROC-AUC Comparison ({DATASET_LABELS[activeDataset] || activeDataset})
            </h3>
            {aucChartRows.map((row) => {
              const pct = Math.max(0, Math.min(100, row.auc * 100));
              const isBest = row.model === bestModelName;
              return (
                <div className="chart-row" key={row.model}>
                  <span style={{ fontWeight: isBest ? 700 : 500 }}>
                    {row.model} {isBest ? "★" : ""}
                  </span>
                  <div className="chart-bar-wrap">
                    <div
                      className={`chart-bar-fill ${isBest ? "best" : ""}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span style={{ textAlign: "right", fontWeight: 700 }}>
                    {row.auc.toFixed(3)}
                  </span>
                </div>
              );
            })}
          </div>
        )}

        <div role="status" className="visually-hidden">
          {sortAnnouncement}
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="phase2-table-caption"
          className="table-wrapper"
        >
          <table className="data-table">
            <caption id="phase2-table-caption">
              {DATASET_LABELS[activeDataset] || activeDataset} — Test Evaluation Metrics
            </caption>
            <thead>
              <tr>
                {COLUMNS.map((col) => {
                  const isSorted = sortKey === col.key;
                  return (
                    <th
                      key={col.key}
                      scope="col"
                      aria-sort={isSorted ? sortDir : undefined}
                    >
                      <button
                        type="button"
                        className="sort-btn"
                        aria-description="Sortable"
                        onClick={() => handleSort(col)}
                      >
                        <span>{col.label}</span>
                        <span className="sort-indicator" aria-hidden="true" />
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((r) => {
                const isBest = r.model === bestModelName;
                return (
                  <tr key={r.model} className={isBest ? "best-row" : ""}>
                    <th scope="row">
                      {r.model} {isBest && <span className="badge">Best</span>}
                    </th>
                    <td data-label="ROC-AUC">{r.auc.toFixed(4)}</td>
                    <td data-label="F1-Macro">{r.f1_macro.toFixed(4)}</td>
                    <td data-label="MCC">{r.mcc.toFixed(4)}</td>
                    <td data-label="Precision">{r.precision.toFixed(4)}</td>
                    <td data-label="Recall">{r.recall.toFixed(4)}</td>
                    <td data-label="Avg Precision">{r.avg_precision.toFixed(4)}</td>
                    <td data-label="Fit Time (s)">{r.fit_time.toFixed(3)}</td>
                    <td data-label="Tuned">{r.is_tuned ? "Yes" : "Baseline"}</td>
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
          <p className="card-desc">
            Out-of-fold meta-learner gains over the strongest standalone Level-0 model.
          </p>
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="phase5-table-caption"
            className="table-wrapper"
          >
            <table className="data-table">
              <caption id="phase5-table-caption">
                Stacking Ensemble Out-of-Fold &amp; Meta-Learner Results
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
                    <td data-label="Best Level-0">{row["Best Level-0"]}</td>
                    <td data-label="Best L0 AUC">{Number(row["Best L0 AUC"]).toFixed(4)}</td>
                    <td data-label="Ensemble AUC">{Number(row["Ensemble AUC"]).toFixed(4)}</td>
                    <td data-label="Meta-Learner">{row["Meta-Learner"]}</td>
                    <td data-label="Improvement">+{Number(row.Improvement).toFixed(4)}</td>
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

import { useId, useMemo, useState } from 'react';

const DATASET_NAMES = {
  pima_indians_diabetes: 'PIMA Indians Diabetes',
  uci_heart_disease: 'UCI Heart Disease',
  framingham_heart_study: 'Framingham Heart Study',
  kaggle_symptom_disease: 'Kaggle Symptom-Disease',
};

function formatModel(name) {
  return String(name).replaceAll('_', ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function BenchmarksPanel({ metrics }) {
  const baseId = useId();
  const phase2Summary = metrics?.phase2_summary || {};
  const phase2ByDataset = metrics?.phase2_by_dataset || {};
  const phase5Ensemble = metrics?.phase5_ensemble_summary || [];

  const datasetKeys = Object.keys(phase2ByDataset);
  const [selectedDataset, setSelectedDataset] = useState(datasetKeys[0] || 'uci_heart_disease');
  const [sortBy, setSortBy] = useState('auc');
  const [sortDir, setSortDir] = useState('desc');

  const sortedRows = useMemo(() => {
    const rows = [...(phase2ByDataset[selectedDataset] || [])];
    rows.sort((a, b) => {
      const av = a[sortBy];
      const bv = b[sortBy];
      if (typeof av === 'number' && typeof bv === 'number') {
        return sortDir === 'asc' ? av - bv : bv - av;
      }
      return sortDir === 'asc'
        ? String(av).localeCompare(String(bv))
        : String(bv).localeCompare(String(av));
    });
    return rows;
  }, [phase2ByDataset, selectedDataset, sortBy, sortDir]);

  const toggleSort = (col) => {
    if (sortBy === col) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortBy(col);
      setSortDir('desc');
    }
  };

  return (
    <div>
      <section aria-labelledby={`${baseId}-summary-heading`}>
        <h2 id={`${baseId}-summary-heading`} className="card-title" style={{ marginBottom: '0.9rem' }}>
          Phase 2 Best Models by Dataset
        </h2>
        <div className="summary-cards">
          {Object.entries(phase2Summary).map(([ds, info]) => (
            <article key={ds} className="card">
              <div style={{ fontSize: '0.84rem', fontWeight: 700, color: 'var(--text-muted)' }}>
                {DATASET_NAMES[ds] || ds}
              </div>
              <div className="stat-value">{Number(info.best_auc).toFixed(3)} AUC</div>
              <div style={{ fontSize: '0.9rem', marginBottom: '0.35rem' }}>
                Best Model: <strong>{formatModel(info.best_model)}</strong>
              </div>
              <div className="field-unit">
                F1: {Number(info.best_f1).toFixed(3)} · MCC: {Number(info.best_mcc).toFixed(3)}
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="card" style={{ marginBottom: '1.5rem' }}>
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '0.75rem',
            marginBottom: '1rem',
          }}
        >
          <div>
            <h2 className="card-title">Phase 2 Classical Model Leaderboard</h2>
            <p className="card-desc" style={{ margin: 0 }}>
              Test-set metrics across all 9 classical baselines and tuned estimators.
            </p>
          </div>
          <div className="field" style={{ minWidth: '240px' }}>
            <label htmlFor={`${baseId}-bench-ds`}>Dataset</label>
            <select
              id={`${baseId}-bench-ds`}
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
            >
              {datasetKeys.map((ds) => (
                <option key={ds} value={ds}>
                  {DATASET_NAMES[ds] || ds}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby={`${baseId}-p2-caption`}
          className="table-wrapper"
        >
          <table className="data-table">
            <caption id={`${baseId}-p2-caption`}>
              {DATASET_NAMES[selectedDataset] || selectedDataset} — Phase 2 Test Evaluation
            </caption>
            <thead>
              <tr>
                <th>
                  <button type="button" className="sort-btn" onClick={() => toggleSort('model')}>
                    Model {sortBy === 'model' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
                  </button>
                </th>
                {[
                  ['auc', 'ROC-AUC'],
                  ['f1_macro', 'F1 Macro'],
                  ['mcc', 'MCC'],
                  ['precision', 'Precision'],
                  ['recall', 'Recall'],
                  ['fit_time', 'Fit Time (s)'],
                ].map(([key, label]) => (
                  <th key={key}>
                    <button type="button" className="sort-btn" onClick={() => toggleSort(key)}>
                      {label} {sortBy === key ? (sortDir === 'desc' ? '↓' : '↑') : ''}
                    </button>
                  </th>
                ))}
                <th>Tuned</th>
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((row) => (
                <tr key={row.model}>
                  <th>{formatModel(row.model)}</th>
                  <td data-label="ROC-AUC">{row.auc.toFixed(4)}</td>
                  <td data-label="F1 Macro">{row.f1_macro.toFixed(4)}</td>
                  <td data-label="MCC">{row.mcc.toFixed(4)}</td>
                  <td data-label="Precision">{row.precision.toFixed(4)}</td>
                  <td data-label="Recall">{row.recall.toFixed(4)}</td>
                  <td data-label="Fit Time (s)">{row.fit_time.toFixed(3)}</td>
                  <td data-label="Tuned">{row.is_tuned ? 'Yes' : 'Default'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {phase5Ensemble.length > 0 && (
        <section className="card">
          <h2 className="card-title">Phase 5 Stacking Ensemble Summary</h2>
          <p className="card-desc">
            Out-of-fold meta-learner gains over the strongest single Level-0 estimator.
          </p>
          <div
            tabIndex={0}
            role="region"
            aria-labelledby={`${baseId}-p5-caption`}
            className="table-wrapper"
          >
            <table className="data-table">
              <caption id={`${baseId}-p5-caption`}>Phase 5 Stacking Ensemble Results</caption>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Best Level-0</th>
                  <th>Best L0 AUC</th>
                  <th>Ensemble AUC</th>
                  <th>Meta-Learner</th>
                  <th>Improvement</th>
                </tr>
              </thead>
              <tbody>
                {phase5Ensemble.map((row) => (
                  <tr key={row.Dataset}>
                    <th>{DATASET_NAMES[row.Dataset] || row.Dataset}</th>
                    <td data-label="Best Level-0">{row['Best Level-0']}</td>
                    <td data-label="Best L0 AUC">{Number(row['Best L0 AUC']).toFixed(4)}</td>
                    <td data-label="Ensemble AUC">{Number(row['Ensemble AUC']).toFixed(4)}</td>
                    <td data-label="Meta-Learner">{row['Meta-Learner']}</td>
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

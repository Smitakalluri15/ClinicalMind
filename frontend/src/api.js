const API_BASE = import.meta.env.VITE_API_URL || '';

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed with status ${response.status}`);
  }
  return payload;
}

export function fetchHealth() {
  return requestJson('/health');
}

export function fetchModels() {
  return requestJson('/api/models');
}

export function fetchDatasets() {
  return requestJson('/api/datasets');
}

export function fetchMetrics() {
  return requestJson('/api/metrics');
}

export function runPrediction({ datasetName, modelName, features }) {
  return requestJson('/api/predict', {
    method: 'POST',
    body: JSON.stringify({
      dataset_name: datasetName,
      model_name: modelName,
      features,
    }),
  });
}

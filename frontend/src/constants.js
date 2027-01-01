function isLoopbackHostname(hostname) {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]";
}

function normalizeBaseUrl(rawValue) {
  const trimmed = (rawValue || "").trim();
  if (!trimmed) return "";

  const hasScheme = /^[a-zA-Z][a-zA-Z\d+\-.]*:\/\//.test(trimmed);
  const candidate = hasScheme ? trimmed : `https://${trimmed}`;

  try {
    const parsed = new URL(candidate);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "";
    }
    if (!hasScheme && isLoopbackHostname(parsed.hostname)) {
      parsed.protocol = "http:";
    }
    const cleanPath = parsed.pathname.replace(/\/+$/, "");
    return `${parsed.origin}${cleanPath}`;
  } catch {
    return "";
  }
}

function isLoopbackHost() {
  if (typeof window === "undefined") return false;
  return isLoopbackHostname(window.location.hostname);
}

export const API_BASE_URL = normalizeBaseUrl(import.meta.env.VITE_API_URL);
export const API_DOCS_URL = API_BASE_URL ? `${API_BASE_URL}/docs` : "/docs";
export const MLFLOW_UI_URL =
  normalizeBaseUrl(import.meta.env.VITE_MLFLOW_URL) ||
  (import.meta.env.DEV || isLoopbackHost() ? "http://127.0.0.1:5001/" : "");

export const DATASET_LABELS = {
  uci_heart_disease: "UCI Heart Disease",
  pima_indians_diabetes: "PIMA Indians Diabetes",
  framingham_heart_study: "Framingham Heart Study (10-yr CHD)",
  kaggle_symptom_disease: "Kaggle Symptom-Disease (41 Classes)",
};

export const SAMPLE_PRESETS = {
  uci_heart_disease: {
    low: {
      label: "Load Low-Risk Patient",
      values: {
        age: 41, sex: 0, cp: 2, trestbps: 118, chol: 195,
        fbs: 0, restecg: 0, thalach: 175, exang: 0,
        oldpeak: 0.0, slope: 1, ca: 0, thal: 3,
      },
    },
    high: {
      label: "Load High-Risk Patient",
      values: {
        age: 64, sex: 1, cp: 4, trestbps: 160, chol: 295,
        fbs: 1, restecg: 2, thalach: 108, exang: 1,
        oldpeak: 3.2, slope: 3, ca: 3, thal: 7,
      },
    },
  },
  pima_indians_diabetes: {
    low: {
      label: "Load Low-Risk Patient",
      values: {
        Pregnancies: 1, Glucose: 92, BloodPressure: 68, SkinThickness: 22,
        Insulin: 80, BMI: 24.5, DiabetesPedigreeFunction: 0.25, Age: 26,
      },
    },
    high: {
      label: "Load High-Risk Patient",
      values: {
        Pregnancies: 6, Glucose: 178, BloodPressure: 86, SkinThickness: 35,
        Insulin: 210, BMI: 38.4, DiabetesPedigreeFunction: 0.92, Age: 49,
      },
    },
  },
  framingham_heart_study: {
    low: {
      label: "Load Low-Risk Patient",
      values: {
        male: 0, age: 39, education: 3, currentSmoker: 0, cigsPerDay: 0,
        BPMeds: 0, prevalentStroke: 0, prevalentHyp: 0, diabetes: 0,
        totChol: 190, sysBP: 112, diaBP: 72, BMI: 22.8, heartRate: 68, glucose: 78,
      },
    },
    high: {
      label: "Load High-Risk Patient",
      values: {
        male: 1, age: 63, education: 1, currentSmoker: 1, cigsPerDay: 30,
        BPMeds: 1, prevalentStroke: 0, prevalentHyp: 1, diabetes: 1,
        totChol: 290, sysBP: 176, diaBP: 104, BMI: 31.5, heartRate: 88, glucose: 165,
      },
    },
  },
  kaggle_symptom_disease: {
    fungal: {
      label: "Skin / Fungal Symptoms",
      symptoms: ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic _patches"],
    },
    migraine: {
      label: "Neurological / Migraine Symptoms",
      symptoms: ["acidity", "indigestion", "headache", "blurred_and_distorted_vision", "excessive_hunger", "stiff_neck", "irritability", "visual_disturbances"],
    },
    diabetes: {
      label: "Metabolic / Diabetes Symptoms",
      symptoms: ["fatigue", "weight_loss", "restlessness", "lethargy", "irregular_sugar_level", "blurred_and_distorted_vision", "excessive_hunger", "increased_appetite", "polyuria"],
    },
  },
};

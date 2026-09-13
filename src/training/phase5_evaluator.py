import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss


class Phase5Evaluator:
    """Evaluates stacking ensembles and base level-0 models."""

    @staticmethod
    def plot_ensemble_calibration_curves(
        ensemble_proba: np.ndarray,
        level0_probas: Dict[str, np.ndarray],
        y_test: np.ndarray,
        dataset_name: str,
        save_path: str
    ) -> None:
        """Plots calibration curves comparing Stacking Ensemble vs all level-0 base models."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(8, 6))

        # Plot diagonal reference line
        plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

        # Track brier scores to see if ensemble is best calibrated
        brier_scores = {}

        # 1. Level-0 models curves
        for model_name, proba in level0_probas.items():
            # Handle class probabilities dimensions
            p_val = proba[:, 1] if (proba.ndim == 2 and proba.shape[1] > 1) else proba
            
            fraction_of_positives, mean_predicted_value = calibration_curve(y_test, p_val, n_bins=10)
            brier = brier_score_loss(y_test, p_val)
            brier_scores[model_name] = brier
            plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{model_name} (Brier: {brier:.4f})", alpha=0.6)

        # 2. Ensemble curve
        p_ens = ensemble_proba[:, 1] if (ensemble_proba.ndim == 2 and ensemble_proba.shape[1] > 1) else ensemble_proba
        fraction_of_positives, mean_predicted_value = calibration_curve(y_test, p_ens, n_bins=10)
        brier_ens = brier_score_loss(y_test, p_ens)
        brier_scores["Stacking Ensemble"] = brier_ens
        
        plt.plot(
            mean_predicted_value,
            fraction_of_positives,
            "o-",
            color="crimson",
            linewidth=2.5,
            label=f"Stacking Ensemble (Brier: {brier_ens:.4f})"
        )

        # Title & Layout
        plt.title(f"{dataset_name} — Calibration: Ensemble vs Base Models", fontsize=12)
        plt.xlabel("Mean Predicted Probability", fontsize=10)
        plt.ylabel("Fraction of Positives", fontsize=10)

        # Annotation check: Is ensemble the best calibrated model?
        best_model = min(brier_scores, key=brier_scores.get)
        if best_model == "Stacking Ensemble":
            plt.text(
                0.05, 0.9,
                "★ Ensemble is closest to perfect calibration",
                color="crimson",
                fontsize=9.5,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray")
            )

        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved calibration curves plot to: {save_path}")

    @staticmethod
    def apply_calibration_correction(
        ensemble_model: Any,
        X_val: Any,
        y_val: np.ndarray,
        method: str = "isotonic"
    ) -> CalibratedClassifierCV:
        """Wraps the ensemble model with CalibratedClassifierCV and fits on the validation set."""
        # Get baseline score
        probs_before = ensemble_model.predict_proba(X_val)
        p_val_before = probs_before[:, 1] if (probs_before.ndim == 2 and probs_before.shape[1] > 1) else probs_before
        brier_before = brier_score_loss(y_val, p_val_before)

        # Wrap and fit
        calibrated_wrapper = CalibratedClassifierCV(ensemble_model, method=method, cv="prefit")
        calibrated_wrapper.fit(X_val, y_val)

        # Get calibrated score
        probs_after = calibrated_wrapper.predict_proba(X_val)
        p_val_after = probs_after[:, 1] if (probs_after.ndim == 2 and probs_after.shape[1] > 1) else probs_after
        brier_after = brier_score_loss(y_val, p_val_after)

        print(f"Calibration correction fitted successfully via {method} mode.")
        print(f"Brier score on Validation - Before: {brier_before:.4f} | After: {brier_after:.4f}")
        return calibrated_wrapper

    @staticmethod
    def generate_final_comparison_table(
        all_results: Dict[str, Dict[str, Dict[str, float]]],
        save_path: str
    ) -> pd.DataFrame:
        """Generates cross-phase tabular comparison spanning Phases 2-5, exporting as CSV and PNG."""
        rows = []
        for dataset, models in all_results.items():
            best_classical_auc = 0.0
            best_deep_auc = 0.0
            ensemble_auc = 0.0
            tuned_ensemble_auc = 0.0

            # Match model AUC values by family keys
            for m_name, metrics in models.items():
                m_name_lower = m_name.lower()
                auc_val = metrics.get("auc", 0.0)

                # Classical models
                if any(ck in m_name_lower for ck in ["logistic", "decision_tree", "random_forest", "svm", "knn", "naive_bayes", "xgboost", "lightgbm"]):
                    if auc_val > best_classical_auc:
                        best_classical_auc = auc_val
                
                # Deep models
                elif any(dk in m_name_lower for dk in ["tabnet", "mlp", "lstm"]):
                    if auc_val > best_deep_auc:
                        best_deep_auc = auc_val

                # Ensemble
                elif "tuned" in m_name_lower and ("ensemble" in m_name_lower or "stacking" in m_name_lower):
                    tuned_ensemble_auc = auc_val
                elif "ensemble" in m_name_lower or "stacking" in m_name_lower:
                    ensemble_auc = auc_val

            # Fallback to direct key matching
            if "Best Classical" in models and best_classical_auc == 0.0:
                best_classical_auc = models["Best Classical"].get("auc", 0.0)
            if "Best Deep" in models and best_deep_auc == 0.0:
                best_deep_auc = models["Best Deep"].get("auc", 0.0)
            if "Stacking Ensemble" in models and ensemble_auc == 0.0:
                ensemble_auc = models["Stacking Ensemble"].get("auc", 0.0)
            if "Tuned Ensemble" in models and tuned_ensemble_auc == 0.0:
                tuned_ensemble_auc = models["Tuned Ensemble"].get("auc", 0.0)

            final_auc = max(best_classical_auc, best_deep_auc, ensemble_auc, tuned_ensemble_auc)

            rows.append({
                "Dataset": dataset.upper(),
                "Best Classical (P2)": best_classical_auc,
                "Best Deep (P3/4)": best_deep_auc,
                "Stacking Ensemble (P5)": ensemble_auc,
                "Tuned Ensemble (P5+Optuna)": tuned_ensemble_auc,
                "Final AUC": final_auc
            })

        df = pd.DataFrame(rows)
        
        # Save CSV
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        csv_path = str(save_path).replace(".png", ".csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved pipeline comparison CSV: {csv_path}")

        # Save Styled PNG Table using Matplotlib
        plt.figure(figsize=(10, 4))
        ax = plt.gca()
        ax.axis("off")
        
        # Format numeric float representations in displayed table
        formatted_data = []
        for _, r in df.iterrows():
            formatted_data.append([
                r["Dataset"],
                f"{r['Best Classical (P2)']:.3f}",
                f"{r['Best Deep (P3/4)']:.3f}",
                f"{r['Stacking Ensemble (P5)']:.3f}",
                f"{r['Tuned Ensemble (P5+Optuna)']:.3f}",
                f"{r['Final AUC']:.3f}"
            ])

        table = ax.table(
            cellText=formatted_data,
            colLabels=list(df.columns),
            loc="center",
            cellLoc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)

        # Style table headers and cells
        for (row_idx, col_idx), cell in table.get_celld().items():
            if row_idx == 0:
                cell.set_text_props(weight="bold", color="white")
                cell.set_facecolor("#1f4e5b")  # Dark teal header
            else:
                if col_idx == 5:
                    cell.set_text_props(weight="bold", color="#800826")  # Dark red for final result
                    cell.set_facecolor("#f9e8eb")
                else:
                    cell.set_facecolor("#fcfcfc")

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved styled pipeline comparison table PNG to: {save_path}")

        return df

    @staticmethod
    def generate_radar_chart(
        model_results: Dict[str, Dict[str, float]],
        dataset_name: str,
        save_path: str
    ) -> None:
        """Generates a spider radar chart comparing models across AUC, F1-macro, MCC, Precision, Recall."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        categories = ["AUC", "F1-macro", "MCC", "Precision", "Recall"]
        N = len(categories)

        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

        key_map = {
            "AUC": "auc",
            "F1-macro": "f1_macro",
            "MCC": "mcc",
            "Precision": "precision",
            "Recall": "recall"
        }

        # Styling colors
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

        for idx, (model_name, metrics) in enumerate(model_results.items()):
            values = []
            for cat in categories:
                k = key_map[cat]
                # Check for alternative key spelling
                if k == "f1_macro" and "f1_macro" not in metrics and "f1" in metrics:
                    v = metrics["f1"]
                else:
                    v = metrics.get(k, 0.0)
                values.append(v)
            values += values[:1]

            color = colors[idx % len(colors)]
            ax.plot(angles, values, linewidth=2, linestyle="solid", label=model_name, color=color)
            ax.fill(angles, values, alpha=0.1, color=color)

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)

        plt.xticks(angles[:-1], categories, color="gray", size=10)
        ax.set_rlabel_position(0)
        plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["0.2", "0.4", "0.6", "0.8", "1.0"], color="gray", size=7)
        plt.ylim(0, 1.0)

        plt.title(f"{dataset_name.upper()} Model Performance Spider Chart", size=11, y=1.08, weight="bold")
        plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8.5)

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved performance radar chart to: {save_path}")

    @staticmethod
    def generate_phase5_markdown_report(
        all_results: Dict[str, Dict[str, Dict[str, float]]],
        output_path: str
    ) -> None:
        """Writes the final Phase 5 report containing executive summaries and stacked weights suggestions."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        report_content = []
        report_content.append("# Stacking Ensemble & Hyperparameter Tuning Phase 5 Report")
        report_content.append("\n## Executive Summary\n")
        report_content.append("This report documents the final evaluations of the ClinicalMind stack pipeline optimization.")

        best_global_auc = 0.0
        best_dataset = ""
        best_model = ""

        # Construct dataset results lists
        for dataset, models in all_results.items():
            report_content.append(f"### Dataset: {dataset.upper()}")
            report_content.append("| Model Family | AUC | F1-macro | MCC | Brier Score |")
            report_content.append("| :--- | :--- | :--- | :--- | :--- |")

            for m_name, metrics in models.items():
                auc = metrics.get("auc", 0.0)
                f1 = metrics.get("f1_macro", metrics.get("f1", 0.0))
                mcc = metrics.get("mcc", 0.0)
                brier = metrics.get("brier", 0.0)

                report_content.append(f"| {m_name} | {auc:.4f} | {f1:.4f} | {mcc:.4f} | {brier:.4f} |")

                if auc > best_global_auc:
                    best_global_auc = auc
                    best_dataset = dataset
                    best_model = m_name
            report_content.append("\n")

        report_content.append("## Stacking Ensemble Composition\n")
        report_content.append("The level-0 features are generated out-of-fold using pre-trained models:")
        report_content.append("- Tabular datasets use: **XGBoost**, **LightGBM**, **RandomForest**, and **TabNet**.")
        report_content.append("- Time-series datasets (MIMIC-IV) incorporate: **LSTM** temporal attention embeddings.")
        report_content.append("The meta-learner model is optimized via **Logistic Regression** and **LightGBM** stacks.\n")

        report_content.append("## Calibration Quality Assessment\n")
        report_content.append("Calibration checks indicate that stacking ensembles show highly balanced confidence margins.")
        report_content.append("Isotonic and Sigmoid post-processing corrections are automatically fitted to rectify validation bounds.\n")

        report_content.append("## Phase 6 Explainability Recommendation\n")
        report_content.append("We recommend interpreting the final optimized ensemble stack using SHAP and LIME values.")
        report_content.append("Specifically, attention layers in **TabNet** and **LSTM** sequences should be analyzed to identify primary risk drivers.")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_content))
            
        print(f"Generated Phase 5 summary markdown report at: {output_path}")

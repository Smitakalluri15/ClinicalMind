import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from seaborn.matrix import ClusterGrid

from src.utils.logger import get_logger

logger = get_logger()



class EDAAnalyzer:
    """A reusable EDA analyzer that generates summary statistics and plots

    tailored for ClinicalMind clinical datasets.
    """

    def __init__(self) -> None:
        # ClinicalMind color scheme
        self.primary_blue = "#1F4E79"
        self.secondary_blue = "#2E75B6"
        self.background_light = "#F2F4F7"
        self.palette = [self.secondary_blue, self.primary_blue]

        # Apply standard seaborn style
        sns.set_theme(style="whitegrid")

    def summarize(self, X: pd.DataFrame, y: pd.Series, dataset_name: str) -> Dict[str, Any]:
        """Prints high-level summary statistics of the dataset and returns a stats dictionary.

        Args:
            X: Feature matrix.
            y: Target column.
            dataset_name: Name of the dataset.

        Returns:
            Dict[str, Any]: Consolidated summary statistics.
        """
        logger.info(f"Summarizing dataset: {dataset_name}")

        shape = X.shape
        dtypes = X.dtypes.to_dict()
        
        # Missing values
        missing_counts = X.isnull().sum()
        missing_percentages = X.isnull().mean() * 100
        
        # Class distribution
        class_counts = y.value_counts()
        class_percentages = y.value_counts(normalize=True) * 100
        
        # Imbalance ratio (minority class / majority class)
        if len(class_counts) >= 2:
            imbalance_ratio = float(class_counts.min() / class_counts.max())
        else:
            imbalance_ratio = 1.0

        # Skewness (for numeric features)
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        skewness = X[numeric_cols].skew().to_dict()
        highly_skewed = {col: skew for col, skew in skewness.items() if abs(skew) > 1}

        # Memory usage
        x_mem = X.memory_usage(deep=True).sum() / (1024 * 1024)
        y_mem = y.memory_usage(deep=True) / (1024 * 1024)
        total_mem_mb = x_mem + y_mem

        # Construct statistics dict
        stats = {
            "dataset_name": dataset_name,
            "n_samples": int(shape[0]),
            "n_features": int(shape[1]),
            "dtypes": {k: str(v) for k, v in dtypes.items()},
            "missing_counts": missing_counts.to_dict(),
            "missing_percentages": missing_percentages.to_dict(),
            "class_distribution": {str(k): int(v) for k, v in class_counts.to_dict().items()},
            "class_percentages": {str(k): float(v) for k, v in class_percentages.to_dict().items()},
            "imbalance_ratio": imbalance_ratio,
            "skewness": skewness,
            "highly_skewed_features": highly_skewed,
            "memory_usage_mb": float(total_mem_mb)
        }

        # Print to console
        print(f"\n==========================================")
        print(f" CLINICALMIND EDA SUMMARY: {dataset_name.upper()}")
        print(f"==========================================")
        print(f"Shape: {shape[0]} samples, {shape[1]} features")
        print(f"Total Memory Usage: {total_mem_mb:.3f} MB")
        
        print("\n--- Missing Values ---")
        missing_summary = pd.DataFrame({
            "Count": missing_counts,
            "Percentage": missing_percentages
        })
        print(missing_summary[missing_summary["Count"] > 0].to_string() if missing_counts.sum() > 0 else "No missing values found.")

        print("\n--- Target Class Distribution ---")
        class_summary = pd.DataFrame({
            "Count": class_counts,
            "Percentage": class_percentages
        })
        print(class_summary.to_string())
        print(f"Imbalance Ratio (minority/majority): {imbalance_ratio:.3f}")

        print("\n--- Highly Skewed Features (|skew| > 1) ---")
        if highly_skewed:
            for col, skew in highly_skewed.items():
                print(f"  - {col}: skewness = {skew:.3f}")
        else:
            print("  None")
        print(f"==========================================\n")

        return stats

    def plot_distributions(
        self, X: pd.DataFrame, y: pd.Series, dataset_name: str, figsize: Tuple[int, int] = (20, 16)
    ) -> plt.Figure:
        """Generates a grid of histograms with overlapping KDEs for the features, colored by class."""
        logger.info(f"Plotting feature distributions for {dataset_name}")
        
        # Select numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        n_features = len(numeric_cols)

        # Handle high-dimensional grids (e.g. MIMIC) to avoid OOM or illegible plots
        max_plot = 20
        if n_features > max_plot:
            logger.warning(
                f"Dataset has {n_features} numeric features. Plotting first {max_plot} "
                "to ensure plot stays readable."
            )
            plot_cols = numeric_cols[:max_plot]
            n_features = max_plot
        else:
            plot_cols = numeric_cols

        if n_features == 0:
            logger.warning("No numeric columns found to plot distributions.")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.text(0.5, 0.5, "No numeric columns found", ha="center", va="center")
            return fig

        ncols = min(n_features, 4)
        nrows = int(np.ceil(n_features / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        axes_flat = axes.flatten() if n_features > 1 else [axes]

        # Combine X and y temporarily to allow seaborn hue mapping
        plot_df = X[plot_cols].copy()
        target_name = y.name if y.name else "target"
        plot_df[target_name] = y

        for i, col in enumerate(plot_cols):
            ax = axes_flat[i]
            skew_score = X[col].skew()
            
            # Determine color palettes based on class count
            n_classes = len(y.unique())
            plot_palette = self.palette if n_classes <= 2 else sns.color_palette("Blues", n_colors=n_classes)

            # Histplot with overlapping KDE
            sns.histplot(
                data=plot_df,
                x=col,
                hue=target_name,
                kde=True,
                ax=ax,
                palette=plot_palette,
                multiple="layer",
                alpha=0.5
            )

            skew_flag = " (Skewed)" if abs(skew_score) > 1 else ""
            ax.set_title(f"{col}\nSkewness: {skew_score:.3f}{skew_flag}", fontsize=10, weight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("")

        # Hide unused subplots
        for j in range(i + 1, len(axes_flat)):
            fig.delaxes(axes_flat[j])

        fig.suptitle(f"Feature Distributions by Class: {dataset_name}", fontsize=16, weight="bold")
        fig.tight_layout()
        return fig

    def plot_correlation_matrix(self, X: pd.DataFrame, dataset_name: str) -> ClusterGrid:
        """Generates a clustered correlation heatmap using Ward linkage and highlights high correlations in red."""
        logger.info(f"Plotting correlation matrix for {dataset_name}")

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        # Limit features for readability
        max_corr_cols = 20
        if len(numeric_cols) > max_corr_cols:
            logger.warning(
                f"Dataset has {len(numeric_cols)} numeric features. Selecting first {max_corr_cols} "
                "for correlation plot to prevent overlapping text labels."
            )
            plot_cols = numeric_cols[:max_corr_cols]
        else:
            plot_cols = numeric_cols

        if len(plot_cols) < 2:
            logger.warning("Fewer than 2 numeric columns found. Skipping correlation clustermap.")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.text(0.5, 0.5, "Too few numeric columns for correlation", ha="center", va="center")
            return fig

        corr_matrix = X[plot_cols].corr().fillna(0)

        # Plot clustermap with Ward linkage
        g = sns.clustermap(
            corr_matrix,
            method="ward",
            cmap="coolwarm",
            annot=True,
            fmt=".2f",
            vmin=-1,
            vmax=1,
            figsize=(12, 10),
            cbar_kws={"label": "Pearson Correlation"}
        )

        ax = g.ax_heatmap
        
        # Identify feature order after clustering to draw border rectangles on matching cells
        reordered_corr = corr_matrix.iloc[g.dendrogram_row.reordered_ind, g.dendrogram_col.reordered_ind]
        n = reordered_corr.shape[0]

        for i in range(n):
            for j in range(n):
                val = reordered_corr.iloc[i, j]
                # Highlight strong correlation pairs (|corr| > 0.7) excluding diagonal (self-correlation)
                if i != j and abs(val) > 0.7:
                    # Draw a red border outline around the cell
                    rect = plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="red", lw=2)
                    ax.add_patch(rect)

        # Apply bold red style to the text labels of high-correlation cells
        for text in ax.texts:
            try:
                val = float(text.get_text())
                if abs(val) > 0.7 and abs(val) < 0.999:
                    text.set_color("red")
                    text.set_weight("bold")
            except ValueError:
                pass

        g.fig.suptitle(f"Clustered Correlation Heatmap (Ward Linkage): {dataset_name}", fontsize=14, weight="bold", y=1.02)
        return g

    def plot_missing_heatmap(self, X: pd.DataFrame, dataset_name: str) -> plt.Figure:
        """Plots the missingness pattern matrix.

        Rows are ordered by total missing counts, and columns indicate feature missingness.
        """
        logger.info(f"Plotting missing heatmap for {dataset_name}")

        missing_df = X.isnull()
        
        # Sort rows by missing count
        row_missing_counts = missing_df.sum(axis=1)
        sorted_indices = row_missing_counts.sort_values(ascending=False).index
        missing_df_sorted = missing_df.loc[sorted_indices]

        # Calculate percentages to flag columns
        missing_pct = X.isnull().mean()
        flagged_cols = missing_pct[missing_pct > 0.30].index.tolist()

        # Rename columns to show asterisk if missingness > 30%
        x_labels = []
        for col in missing_df_sorted.columns:
            pct = missing_pct[col]
            if pct > 0.30:
                x_labels.append(f"{col} *")
            else:
                x_labels.append(col)

        fig, ax = plt.subplots(figsize=(12, 8))

        # Binary colormap: present (#F2F4F7) vs missing (#2E75B6)
        from matplotlib.colors import ListedColormap
        cmap_missing = ListedColormap([self.background_light, self.secondary_blue])

        sns.heatmap(
            missing_df_sorted,
            cmap=cmap_missing,
            cbar=False,
            yticklabels=False,
            ax=ax
        )

        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
        ax.set_xlabel("Features")
        ax.set_ylabel("Samples (Sorted by missingness count, highest at top)")

        title_text = f"Missingness Pattern Matrix: {dataset_name}"
        if flagged_cols:
            title_text += f"\nFlagged features with >30% missing values (*) : {', '.join(flagged_cols)}"
            
        ax.set_title(title_text, fontsize=12, weight="bold")
        
        # Draw footnote
        fig.text(
            0.02, 0.01, 
            f"Note: Blue cells denote missing values; light gray indicates present values.",
            fontsize=9, style="italic"
        )
        
        fig.tight_layout()
        return fig

    def plot_class_imbalance(self, y: pd.Series, dataset_name: str) -> plt.Figure:
        """Generates a bar plot showing class distribution and gives a SMOTE recommendation if imbalance is high."""
        logger.info(f"Plotting class imbalance for {dataset_name}")

        counts = y.value_counts()
        total = len(y)
        min_class_ratio = y.value_counts(normalize=True).min()

        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Determine bar colors
        n_classes = len(counts)
        bar_colors = [self.primary_blue, self.secondary_blue]
        if n_classes > 2:
            bar_colors = sns.color_palette("Blues_r", n_colors=n_classes)
        elif n_classes == 1:
            bar_colors = [self.primary_blue]

        # Draw bars
        bars = ax.bar([str(c) for c in counts.index], counts.values, color=bar_colors[:n_classes], edgecolor="black", width=0.6)

        # Annotate count and percentage on top of each bar
        for bar in bars:
            height = bar.get_height()
            pct = (height / total) * 100
            ax.annotate(
                f"{int(height)}\n({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=10, weight="bold"
            )

        ax.set_title(f"Target Class Distribution: {dataset_name}", fontsize=12, weight="bold")
        ax.set_xlabel("Class Target Label")
        ax.set_ylabel("Number of Samples")
        
        # Make the y limit slightly higher to fit labels
        ax.set_ylim(0, max(counts.values) * 1.15)

        # Check SMOTE recommendation
        if min_class_ratio < 0.30:
            rec_text = (
                "⚠️ Class Imbalance Warning:\n"
                f"Minority class ratio is {min_class_ratio:.1%} (< 30%).\n"
                "Recommendation: Apply SMOTE (Synthetic Minority\n"
                "Over-sampling) during preprocessing."
            )
            ax.text(
                0.95, 0.95, rec_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFE6E6", edgecolor="red", alpha=0.9)
            )

        fig.tight_layout()
        return fig

    def generate_full_report(
        self, X: pd.DataFrame, y: pd.Series, dataset_name: str, output_dir: str
    ) -> Dict[str, Any]:
        """Runs the entire EDA suite, saves all visual reports, and returns summary stats.

        Args:
            X: Features DataFrame.
            y: Targets Series.
            dataset_name: Name of the dataset.
            output_dir: Directory where the output plots will be saved.

        Returns:
            Dict[str, Any]: Summary statistics dictionary.
        """
        logger.info(f"Generating full EDA report for {dataset_name} at: {output_dir}")
        
        # 1. Print and get summary stats
        stats = self.summarize(X, y, dataset_name)

        # Create output directory specific to dataset
        save_path = Path(output_dir) / dataset_name
        save_path.mkdir(parents=True, exist_ok=True)

        # 2. Plot distributions
        fig_dist = self.plot_distributions(X, y, dataset_name)
        fig_dist.savefig(save_path / "distributions.png", dpi=150, bbox_inches="tight")
        plt.close(fig_dist)

        # 3. Plot correlation matrix
        g_corr = self.plot_correlation_matrix(X, dataset_name)
        if isinstance(g_corr, ClusterGrid):
            g_corr.savefig(save_path / "correlation_matrix.png", dpi=150, bbox_inches="tight")
            plt.close(g_corr.fig)
        else:
            g_corr.savefig(save_path / "correlation_matrix.png", dpi=150, bbox_inches="tight")
            plt.close(g_corr)

        # 4. Plot missing heatmap
        fig_miss = self.plot_missing_heatmap(X, dataset_name)
        fig_miss.savefig(save_path / "missing_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close(fig_miss)

        # 5. Plot class imbalance
        fig_imb = self.plot_class_imbalance(y, dataset_name)
        fig_imb.savefig(save_path / "class_imbalance.png", dpi=150, bbox_inches="tight")
        plt.close(fig_imb)

        logger.info(f"EDA report successfully completed and saved for {dataset_name}.")
        return stats

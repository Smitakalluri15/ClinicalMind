import os
import pytest
import pandas as pd
import numpy as np
from src.data.eda import EDAAnalyzer


@pytest.fixture
def analyzer():
    return EDAAnalyzer()


def test_eda_analyzer_workflow(tmp_path, analyzer):
    # Seed generator for reproducibility
    np.random.seed(42)
    n_samples = 100

    # Build dummy DataFrame with various numeric, skewed, and missing columns
    data = {
        'age': np.random.normal(55, 12, n_samples),
        'chol': np.random.normal(220, 40, n_samples),
        'skewed_feat': np.random.exponential(8, n_samples),  # Highly right-skewed
        'missing_feat': [np.nan if i % 5 == 0 else np.random.rand() for i in range(n_samples)],  # 20% missing
        'high_missing_feat': [np.nan if i % 2 == 0 else np.random.rand() for i in range(n_samples)]  # 50% missing
    }

    X = pd.DataFrame(data)
    # Target has class imbalance (20% positive, 80% negative) to trigger SMOTE warning
    y = pd.Series([1] * 20 + [0] * 80, name='target')

    # Execute EDA Report generation
    stats = analyzer.generate_full_report(X, y, "mock_clinical_dataset", str(tmp_path))

    # Assert stats calculations
    assert stats['dataset_name'] == "mock_clinical_dataset"
    assert stats['n_samples'] == 100
    assert stats['n_features'] == 5
    assert stats['class_distribution'] == {'0': 80, '1': 20}
    assert stats['imbalance_ratio'] == 0.25
    assert stats['missing_counts']['high_missing_feat'] == 50
    assert stats['missing_percentages']['high_missing_feat'] == 50.0
    assert stats['skewness']['skewed_feat'] > 1.0

    # Assert that plot PNGs were successfully saved to output directory
    output_dir = tmp_path / "mock_clinical_dataset"
    assert output_dir.exists()
    assert (output_dir / "distributions.png").exists()
    assert (output_dir / "correlation_matrix.png").exists()
    assert (output_dir / "missing_heatmap.png").exists()
    assert (output_dir / "class_imbalance.png").exists()

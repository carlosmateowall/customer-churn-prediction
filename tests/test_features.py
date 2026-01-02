import pytest
import pandas as pd
import numpy as np
from src.features.feature_engineering import ChurnFeatureEngineering


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "customer_id": range(n),
        "last_login": pd.date_range("2024-01-01", periods=n, freq="D"),
        "total_usage": np.random.randint(10, 500, n),
        "usage_last_month": np.random.randint(0, 100, n),
        "usage_prev_month": np.random.randint(0, 100, n),
        "months_as_customer": np.random.randint(1, 60, n),
        "total_revenue": np.random.uniform(100, 10000, n),
        "discount_pct": np.random.uniform(0, 0.3, n),
        "num_complaints": np.random.randint(0, 10, n),
        "num_resolved_complaints": np.random.randint(0, 8, n),
        "num_products": np.random.randint(1, 5, n),
    })


def test_recency_features(sample_df):
    fe = ChurnFeatureEngineering(sample_df)
    fe.create_recency_features()
    assert "days_since_last_login" in fe.df.columns
    assert "is_inactive_30d" in fe.df.columns
    assert fe.df["is_inactive_30d"].isin([0, 1]).all()


def test_engagement_features(sample_df):
    fe = ChurnFeatureEngineering(sample_df)
    fe.create_engagement_features()
    assert "avg_monthly_usage" in fe.df.columns
    assert "declining_usage" in fe.df.columns


def test_build_features_no_errors(sample_df):
    fe = ChurnFeatureEngineering(sample_df)
    result = fe.build_features()
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(sample_df)

'''
Feature Engineering para predição de churn.
'''

import pandas as pd
import numpy as np
from loguru import logger


class ChurnFeatureEngineering:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def create_recency_features(self):
        '''Features baseadas em recência de uso.'''
        self.df["days_since_last_login"] = (
            pd.Timestamp.now() - pd.to_datetime(self.df["last_login"])
        ).dt.days
        self.df["is_inactive_30d"] = (self.df["days_since_last_login"] > 30).astype(int)
        return self

    def create_engagement_features(self):
        '''Features de engajamento do cliente.'''
        self.df["avg_monthly_usage"] = self.df["total_usage"] / self.df["months_as_customer"].clip(1)
        self.df["usage_trend"] = self.df["usage_last_month"] - self.df["usage_prev_month"]
        self.df["declining_usage"] = (self.df["usage_trend"] < 0).astype(int)
        return self

    def create_financial_features(self):
        '''Features financeiras.'''
        self.df["revenue_per_month"] = self.df["total_revenue"] / self.df["months_as_customer"].clip(1)
        self.df["has_discount"] = (self.df["discount_pct"] > 0).astype(int)
        return self

    def create_support_features(self):
        '''Features de suporte ao cliente.'''
        self.df["high_complaint_rate"] = (self.df["num_complaints"] > 3).astype(int)
        self.df["unresolved_complaints"] = (
            self.df["num_complaints"] - self.df["num_resolved_complaints"]
        ).clip(0)
        return self

    def build_features(self) -> pd.DataFrame:
        logger.info("🔧 Construindo features...")
        return (self
                .create_recency_features()
                .create_engagement_features()
                .create_financial_features()
                .create_support_features()
                .df)

    @staticmethod
    def get_feature_columns():
        return [
            "days_since_last_login", "is_inactive_30d",
            "avg_monthly_usage", "usage_trend", "declining_usage",
            "revenue_per_month", "has_discount",
            "high_complaint_rate", "unresolved_complaints",
            "months_as_customer", "num_products"
        ]

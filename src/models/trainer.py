'''
Treinamento e avaliação do modelo de churn.
'''

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix, RocCurveDisplay)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from loguru import logger


class ChurnModelTrainer:
    def __init__(self, df: pd.DataFrame, target_col: str = "churned"):
        self.df = df
        self.target_col = target_col
        self.feature_cols = [c for c in df.columns if c != target_col]
        self.best_model = None
        self.best_score = 0

    def prepare_data(self):
        X = self.df[self.feature_cols]
        y = self.df[self.target_col]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"Train: {len(self.X_train)} | Test: {len(self.X_test)}")
        return self

    def train_and_log(self, model, model_name: str):
        '''Treina modelo e loga no MLflow.'''
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        with mlflow.start_run(run_name=model_name):
            pipeline.fit(self.X_train, self.y_train)
            y_pred = pipeline.predict(self.X_test)
            y_prob = pipeline.predict_proba(self.X_test)[:, 1]

            auc   = roc_auc_score(self.y_test, y_prob)
            report = classification_report(self.y_test, y_pred, output_dict=True)

            mlflow.log_param("model", model_name)
            mlflow.log_metric("auc_roc", auc)
            mlflow.log_metric("precision", report["1"]["precision"])
            mlflow.log_metric("recall", report["1"]["recall"])
            mlflow.log_metric("f1_score", report["1"]["f1-score"])
            mlflow.sklearn.log_model(pipeline, "model")

            logger.info(f"{model_name} | AUC-ROC: {auc:.4f}")

            if auc > self.best_score:
                self.best_score = auc
                self.best_model = pipeline
                mlflow.set_tag("best_model", "true")

        return auc

    def run_experiments(self):
        '''Compara múltiplos modelos.'''
        self.prepare_data()
        mlflow.set_experiment("churn_prediction")

        models = {
            "GradientBoosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42),
            "RandomForest":     RandomForestClassifier(n_estimators=200, random_state=42),
            "LogisticRegression": LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        }

        results = {}
        for name, model in models.items():
            results[name] = self.train_and_log(model, name)

        logger.info(f"🏆 Melhor modelo: {max(results, key=results.get)} | AUC: {self.best_score:.4f}")
        return self.best_model

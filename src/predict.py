"""
predict.py
Load the trained model and score new customers, including a per-customer
SHAP-based explanation of the top factors driving their churn risk.
"""

import os
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


class ChurnPredictor:
    def __init__(self, models_dir: str = MODELS_DIR):
        self.model = joblib.load(os.path.join(models_dir, "churn_model.pkl"))
        self.feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))
        self.categorical_cols = joblib.load(os.path.join(models_dir, "categorical_cols.pkl"))
        self.numeric_cols = joblib.load(os.path.join(models_dir, "numeric_cols.pkl"))
        self.preprocessor = self.model.named_steps["preprocessor"]
        self.classifier = self.model.named_steps["classifier"]

        self._explainer = None  # lazy-loaded, SHAP import is slow

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return churn probability for each row in X (a raw, feature-engineered dataframe)."""
        return self.model.predict_proba(X)[:, 1]

    def _get_explainer(self):
        import shap
        if self._explainer is None:
            if hasattr(self.classifier, "feature_importances_"):
                self._explainer = shap.TreeExplainer(self.classifier)
            else:
                self._explainer = shap.LinearExplainer(
                    self.classifier, np.zeros((1, len(self.feature_names)))
                )
        return self._explainer

    def explain(self, X: pd.DataFrame, top_n: int = 5) -> list:
        """
        Return, for each row in X, a list of (feature, shap_value) tuples for the
        top_n features pushing risk up or down the most (by absolute SHAP value).
        """
        import shap
        X_t = self.preprocessor.transform(X)
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()

        explainer = self._get_explainer()
        shap_values = explainer.shap_values(X_t)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        results = []
        for row in shap_values:
            pairs = list(zip(self.feature_names, row))
            pairs.sort(key=lambda p: abs(p[1]), reverse=True)
            results.append(pairs[:top_n])
        return results

    @staticmethod
    def humanize_feature(feature_name: str) -> str:
        """Turn an encoded feature name like 'Contract_Month-to-month' into readable text."""
        mapping = {
            "tenure": "Customer tenure",
            "MonthlyCharges": "Monthly charges",
            "TotalCharges": "Total charges to date",
            "avg_spend": "Average monthly spend",
            "new_customer": "New customer (<6 months)",
            "high_monthly_charge": "High monthly bill (>$80)",
            "num_services": "Number of add-on services",
            "tenure_per_dollar": "Tenure relative to bill size",
            "SeniorCitizen": "Senior citizen",
        }
        if feature_name in mapping:
            return mapping[feature_name]
        if "_" in feature_name:
            base, value = feature_name.split("_", 1)
            base_readable = mapping.get(base, base)
            return f"{base_readable}: {value}"
        return feature_name


if __name__ == "__main__":
    predictor = ChurnPredictor()
    sample = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "scored_customers.csv"))
    row = sample.iloc[[0]].drop(columns=[
        "customerID", "Churn", "churn_probability", "risk_level", "main_reasons",
        "revenue_at_risk_12mo", "retention_priority", "recommended_action"
    ])
    proba = predictor.predict_proba(row)[0]
    reasons = predictor.explain(row)[0]
    print(f"Churn probability: {proba:.2%}")
    for feat, val in reasons:
        direction = "+" if val > 0 else "-"
        print(f"  {direction} {predictor.humanize_feature(feat)}  (SHAP {val:+.3f})")

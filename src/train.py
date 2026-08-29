"""
train.py
End-to-end training pipeline for the Customer Churn Predictor.

Run with:
    python src/train.py

Produces:
    models/churn_model.pkl            - best tuned model (full sklearn Pipeline)
    models/feature_names.pkl          - post-encoding feature names (for SHAP)
    models/model_comparison.csv       - metrics for all candidate models
    models/feature_importance.csv     - importance ranking from the best model
    data/processed/scored_customers.csv - every customer scored with risk tier,
                                           revenue at risk, and recommendation
    assets/confusion_matrix.png
    assets/feature_importance.png
    assets/model_comparison.png
    assets/shap_summary.png
"""

import sys
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(__file__))

from preprocessing import load_raw_data, clean_data
from features import add_features
from business import classify_risk, revenue_at_risk, retention_priority, recommend_action

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier

RAW_PATH = "data/raw/telco_churn.csv"
MODELS_DIR = "models"
PROCESSED_DIR = "data/processed"
ASSETS_DIR = "assets"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)


def evaluate(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def main():
    print("1. Loading and cleaning data...")
    raw_ids = pd.read_csv(RAW_PATH)["customerID"]
    df = load_raw_data(RAW_PATH)
    df = clean_data(df)
    df = add_features(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    categorical_cols = X.select_dtypes(include=["object","str"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object","str"]).columns.tolist()
    print(f"   {len(categorical_cols)} categorical cols, {len(numeric_cols)} numeric cols")

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, raw_ids, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numeric_cols),
    ])

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(
            random_state=42, eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
        ),
    }

    print("2. Training and comparing baseline models...")
    results = []
    fitted_pipelines = {}
    for name, clf in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, preds, proba)
        metrics["model"] = name
        results.append(metrics)
        fitted_pipelines[name] = pipe
        print(f"   {name:22s} | acc={metrics['accuracy']:.3f} prec={metrics['precision']:.3f} "
              f"rec={metrics['recall']:.3f} f1={metrics['f1']:.3f} auc={metrics['roc_auc']:.3f}")

    comparison_df = pd.DataFrame(results)[
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    ].sort_values("roc_auc", ascending=False)
    comparison_df.to_csv(f"{MODELS_DIR}/model_comparison.csv", index=False)

    best_name = comparison_df.iloc[0]["model"]
    print(f"3. Best baseline model by ROC-AUC: {best_name}")

    print("4. Tuning best model with 5-fold cross-validation...")
    if best_name == "XGBoost":
        base_clf = XGBClassifier(
            random_state=42, eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
        )
        param_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1],
        }
    elif best_name == "Random Forest":
        base_clf = RandomForestClassifier(random_state=42, class_weight="balanced")
        param_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10, None],
        }
    elif best_name == "Gradient Boosting":
        base_clf = GradientBoostingClassifier(random_state=42)
        param_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [2, 3],
        }
    else:
        base_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        param_grid = {"classifier__C": [0.01, 0.1, 1, 10]}

    tuning_pipe = Pipeline([("preprocessor", preprocessor), ("classifier", base_clf)])
    grid = GridSearchCV(tuning_pipe, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print(f"   Best params: {grid.best_params_}")

    final_preds = best_model.predict(X_test)
    final_proba = best_model.predict_proba(X_test)[:, 1]
    final_metrics = evaluate(y_test, final_preds, final_proba)
    print("5. Final tuned model performance:")
    for k, v in final_metrics.items():
        print(f"   {k}: {v:.4f}")

    with open(f"{MODELS_DIR}/final_metrics.json", "w") as f:
        json.dump({"model": best_name, "params": grid.best_params_, "metrics": final_metrics}, f, indent=2)

    cm = confusion_matrix(y_test, final_preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Stay", "Churn"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Stay", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {best_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.barh(comparison_df["model"], comparison_df["roc_auc"], color="#4C72B0")
    plt.xlabel("ROC-AUC")
    plt.title("Model Comparison (ROC-AUC)")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/model_comparison.png", dpi=150)
    plt.close()

    print("6. Extracting feature importance...")
    ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
    all_feature_names = cat_feature_names + numeric_cols
    clf = best_model.named_steps["classifier"]

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.zeros(len(all_feature_names))

    fi_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(f"{MODELS_DIR}/feature_importance.csv", index=False)

    top_fi = fi_df.head(15)
    plt.figure(figsize=(8, 6))
    plt.barh(top_fi["feature"][::-1], top_fi["importance"][::-1], color="#55A868")
    plt.title(f"Top 15 Feature Importances - {best_name}")
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/feature_importance.png", dpi=150)
    plt.close()

    print("7. Computing SHAP values for the test set...")
    try:
        import shap
        X_test_transformed = best_model.named_steps["preprocessor"].transform(X_test)
        if hasattr(X_test_transformed, "toarray"):
            X_test_transformed = X_test_transformed.toarray()

        if best_name in ("XGBoost", "Random Forest", "Gradient Boosting"):
            explainer = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(X_test_transformed)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            background = shap.sample(X_test_transformed, min(100, len(X_test_transformed)))
            explainer = shap.LinearExplainer(clf, background)
            shap_values = explainer.shap_values(X_test_transformed)

        plt.figure()
        shap.summary_plot(shap_values, X_test_transformed, feature_names=all_feature_names,
                           show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(f"{ASSETS_DIR}/shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        shap_ok = True
    except Exception as e:
        print(f"   SHAP step skipped due to: {e}")
        shap_ok = False

    joblib.dump(best_model, f"{MODELS_DIR}/churn_model.pkl")
    joblib.dump(all_feature_names, f"{MODELS_DIR}/feature_names.pkl")
    joblib.dump(categorical_cols, f"{MODELS_DIR}/categorical_cols.pkl")
    joblib.dump(numeric_cols, f"{MODELS_DIR}/numeric_cols.pkl")
    print(f"8. Saved model to {MODELS_DIR}/churn_model.pkl")

    print("9. Scoring the full customer base for the dashboard...")
    full_proba = best_model.predict_proba(X)[:, 1]
    top_features_global = fi_df["feature"].head(6).tolist()

    def readable_reasons(row):
        reasons = []
        if row.get("Contract") == "Month-to-month":
            reasons.append("Month-to-month contract")
        if row.get("tenure", 999) < 12:
            reasons.append("Low tenure")
        if row.get("MonthlyCharges", 0) > 80:
            reasons.append("High monthly bill")
        if row.get("TechSupport") == "No":
            reasons.append("No tech support")
        if row.get("InternetService") == "Fiber optic":
            reasons.append("Fiber optic internet")
        if row.get("PaymentMethod") == "Electronic check":
            reasons.append("Electronic check payment")
        if not reasons:
            reasons.append("Stable usage profile")
        return ", ".join(reasons[:3])

    scored = df.copy()
    scored.insert(0, "customerID", raw_ids.values)
    scored["churn_probability"] = full_proba
    scored["risk_level"] = scored["churn_probability"].apply(classify_risk)
    scored["main_reasons"] = scored.apply(readable_reasons, axis=1)
    scored["revenue_at_risk_12mo"] = scored.apply(
        lambda r: revenue_at_risk(r["MonthlyCharges"], r["churn_probability"]), axis=1)
    scored["retention_priority"] = scored.apply(
        lambda r: retention_priority(r["churn_probability"], r["MonthlyCharges"]), axis=1)
    scored["recommended_action"] = scored.apply(recommend_action, axis=1)

    scored.to_csv(f"{PROCESSED_DIR}/scored_customers.csv", index=False)

    total_revenue_at_risk = scored["revenue_at_risk_12mo"].sum()
    high_risk_count = (scored["risk_level"] == "High").sum()

    summary = {
        "total_customers": int(len(scored)),
        "overall_churn_rate": float(y.mean()),
        "high_risk_customers": int(high_risk_count),
        "medium_risk_customers": int((scored["risk_level"] == "Medium").sum()),
        "low_risk_customers": int((scored["risk_level"] == "Low").sum()),
        "total_revenue_at_risk_12mo": float(total_revenue_at_risk),
        "best_model": best_name,
        "shap_available": shap_ok,
    }
    with open(f"{PROCESSED_DIR}/dashboard_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

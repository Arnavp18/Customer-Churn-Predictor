"""
business.py
Turns raw churn probabilities into business-facing outputs:
risk tiers, revenue-at-risk, retention priority, and recommended actions.
"""

import pandas as pd


def classify_risk(probability: float) -> str:
    """Bucket a churn probability into a business-friendly risk tier."""
    if probability >= 0.75:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"


def revenue_at_risk(monthly_charges: float, churn_probability: float, months: int = 12) -> float:
    """Expected revenue lost over `months` if this customer churns, weighted by probability."""
    return monthly_charges * months * churn_probability


def retention_priority(churn_probability: float, monthly_charges: float) -> float:
    """
    Retention Priority = Churn Probability x Customer Value.
    Ranks *who to call first*, not just who is most likely to leave -
    a $200/mo customer at 70% risk usually outranks a $20/mo customer at 90% risk.
    """
    return churn_probability * monthly_charges


def recommend_action(row: pd.Series) -> str:
    """
    Simple rule-based retention recommendation based on the customer's
    dominant risk driver. Meant to sit alongside (not replace) the
    SHAP-based "why" explanation.
    """
    reasons = []

    if row.get("Contract") == "Month-to-month":
        reasons.append("contract")
    if row.get("MonthlyCharges", 0) > 80:
        reasons.append("price")
    if row.get("tenure", 999) < 6:
        reasons.append("new")
    if row.get("TechSupport") == "No":
        reasons.append("support")
    if row.get("num_services", 99) <= 1:
        reasons.append("engagement")

    if "contract" in reasons:
        return "Offer a discounted 12-month contract to lock in the customer and reduce the incentive to shop around."
    if "support" in reasons:
        return "Proactively offer free tech support / a priority support line — service friction is likely driving dissatisfaction."
    if "price" in reasons:
        return "Offer a loyalty discount or bundle to reduce perceived price pain relative to competitors."
    if "engagement" in reasons and "new" in reasons:
        return "Onboard with a welcome offer highlighting add-on services (security, backup) to increase stickiness early."
    if "new" in reasons:
        return "Send a check-in / satisfaction survey during the first-90-days window when churn risk peaks."
    return "Monitor — no single dominant risk driver; low urgency for proactive outreach."


def build_customer_report(row: pd.Series, probability: float, top_reasons: list) -> dict:
    """Assemble the final per-customer business report."""
    risk = classify_risk(probability)
    return {
        "churn_probability": round(float(probability), 4),
        "risk_level": risk,
        "top_reasons": top_reasons,
        "revenue_at_risk_12mo": round(revenue_at_risk(row.get("MonthlyCharges", 0), probability), 2),
        "retention_priority": round(retention_priority(probability, row.get("MonthlyCharges", 0)), 2),
        "recommended_action": recommend_action(row),
    }

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
]

# Load the trained bundle from the same directory as debate_engine.py
_BUNDLE_PATH = Path(__file__).resolve().parent / "stroke_debate_bundle.joblib"
_BUNDLE = joblib.load(_BUNDLE_PATH)

_CALIBRATED_PANEL = _BUNDLE["calibrated_panel"]
_FEATURE_LABELS = _BUNDLE["feature_labels"]
_LR_PIPE = _BUNDLE["lr_inner_pipe"]
_XGB_PIPE = _BUNDLE["xgb_inner_pipe"]
_MLP_PIPE = _BUNDLE["mlp_inner_pipe"]
_LR_EXP = _BUNDLE["lr_explainer"]
_XGB_EXP = _BUNDLE["xgb_explainer"]
_MLP_EXP = _BUNDLE["mlp_explainer"]


def validate_patient_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures any single-patient form or uploaded CSV matches the exact 10-column contract."""
    clean_df = df.copy()
    for extra_col in ["id", "stroke"]:
        if extra_col in clean_df.columns:
            clean_df = clean_df.drop(columns=[extra_col])

    missing = [col for col in EXPECTED_COLUMNS if col not in clean_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    clean_df = clean_df[EXPECTED_COLUMNS]
    clean_df["age"] = pd.to_numeric(clean_df["age"], errors="coerce")
    clean_df["avg_glucose_level"] = pd.to_numeric(clean_df["avg_glucose_level"], errors="coerce")
    clean_df["bmi"] = pd.to_numeric(clean_df["bmi"], errors="coerce")
    clean_df["hypertension"] = clean_df["hypertension"].astype(int)
    clean_df["heart_disease"] = clean_df["heart_disease"].astype(int)
    return clean_df


def _get_top_drivers(model_name: str, row_df: pd.DataFrame, top_k: int = 2) -> list:
    if model_name == "Logistic Regression":
        x_proc = _LR_PIPE.named_steps["prep"].transform(row_df)
        vals = np.array(_LR_EXP.shap_values(x_proc)).reshape(-1)
    elif model_name == "XGBoost":
        x_proc = _XGB_PIPE.named_steps["prep"].transform(row_df)
        vals = np.array(_XGB_EXP.shap_values(x_proc)).reshape(-1)
    else:
        x_proc = _MLP_PIPE.named_steps["prep"].transform(row_df)
        raw_shap = _MLP_EXP.shap_values(x_proc, silent=True)
        vals = np.array(raw_shap[1] if isinstance(raw_shap, list) else raw_shap[:, :, 1]).reshape(-1)

    top_idx = np.argsort(np.abs(vals))[::-1][:top_k]
    return [
        {"feature": _FEATURE_LABELS[i], "impact": f"{vals[i]:+.2f}"}
        for i in top_idx
    ]


def predict_patient_debate(input_df: pd.DataFrame) -> dict:
    """Runs the 3-specialist debate panel on a 1-row patient DataFrame."""
    row_df = validate_patient_df(input_df).iloc[[0]]
    panel_votes = {}
    yes_count = 0
    risk_list = []

    for name, spec in _CALIBRATED_PANEL.items():
        prob = float(spec["model"].predict_proba(row_df)[:, 1][0])
        vote_yes = prob >= spec["threshold"]
        if vote_yes:
            yes_count += 1
        risk_list.append(prob)

        panel_votes[name] = {
            "role": spec["role"],
            "vote": "YES" if vote_yes else "NO",
            "risk_pct": round(prob * 100, 1),
            "threshold_pct": round(spec["threshold"] * 100, 1),
            "top_drivers": _get_top_drivers(name, row_df, top_k=2),
        }

    ensemble_risk_pct = round(float(np.mean(risk_list)) * 100, 1)

    if yes_count == 3:
        tier, consensus = "RED", "3-0 Unanimous High Risk"
        action = "Immediate physician referral & diagnostic workup recommended."
    elif yes_count == 2:
        tier, consensus = "AMBER", "2-1 Split Decision"
        action = "Flagged for nurse verification & fasting glucose/BP check due to model split."
    elif yes_count == 1:
        tier, consensus = "AMBER", "1-2 Borderline Split"
        action = "One specialist detected elevated risk; recommend secondary nurse review."
    else:
        if ensemble_risk_pct >= 10.0:
            tier, consensus = "AMBER", "3-0 Borderline Watch"
            action = "Unanimous NO vote, but borderline baseline risk; schedule 6-month follow-up."
        else:
            tier, consensus = "GREEN", "3-0 Unanimous Low Risk"
            action = "Routine annual preventive checkup."

    return {
        "final_triage_tier": tier,
        "consensus_status": consensus,
        "ensemble_risk_pct": ensemble_risk_pct,
        "bmi_was_imputed": bool(pd.isna(row_df["bmi"].iloc[0])),
        "clinical_action": action,
        "panel_votes": panel_votes,
    }

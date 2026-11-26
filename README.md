# Stroke Clinical Debate System

A multi-paradigm Clinical Decision Support System (CDSS) for stroke risk screening that replaces single black-box predictions with a **3-Specialist Clinical Debate Panel**, calibrated risk probabilities, SHAP patient-level explanations, and an interactive 4-tab Streamlit application.

> **Disclaimer:** Educational and decision-support prototype only. Not a standalone medical diagnosis.

---

## Key Features

- **Option A Multi-Paradigm Debate Panel:** Combines three distinct model families so no single inductive bias dominates:
  1. **Logistic Regression** *(Linear Risk Specialist — `class_weight="balanced"`)*
  2. **XGBoost** *(Non-Linear Rule Specialist — `scale_pos_weight`)*
  3. **MLP Neural Network** *(Deep Pattern Specialist — trained inside leak-free `ImbPipeline` with `SMOTE`)*
- **Consensus vs. Split-Decision Triage:**
  - **RED (`3–0` Unanimous High Risk):** Immediate physician referral.
  - **AMBER (`2–1` or `1–2` Split Decision):** Flags model disagreement for priority nurse/lab verification.
  - **GREEN (`3–0` Unanimous Low Risk):** Routine annual preventive follow-up.
- **Leak-Free Preprocessing & Missing-BMI Support:** Uses `ColumnTransformer` with `StandardScaler`, `KNNImputer(n_neighbors=5, add_indicator=True)`, and `OneHotEncoder` so patients with unmeasured BMI (`NaN`) are handled safely.
- **Probability Calibration & F2 Threshold Tuning:** Wraps specialists in `CalibratedClassifierCV` (`sigmoid`) and tunes decision cutoffs via out-of-fold `X_train` predictions to maximize **F2-Score** (prioritizing stroke recall).
- **Per-Specialist SHAP Explainability:** Surfaces the top 2 clinical drivers pushing each specialist's `YES` or `NO` vote.

---

## Benchmark Results (Untouched 20% Test Set)

| Model / Ensemble | Tuned Cutoff | PR-AUC | ROC-AUC | Recall | Precision | F2-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Class Weighted) | 9.5% | 0.2304 | 0.8369 | 0.6600 | 0.1875 | 0.4388 |
| XGBoost (Class Weighted) | 6.9% | 0.1889 | 0.8224 | 0.7600 | 0.1583 | 0.4318 |
| Neural Network MLP + SMOTE | 5.8% | 0.1530 | 0.7639 | 0.4800 | 0.1137 | 0.2920 |
| **Debate Panel (2+ Majority Votes)** | — | **0.2220** | **0.8314** | **0.7400** | **0.1888** | **0.4672** |

---

## Repository Structure

```text
├── Main..ipynb                   # EDA, 5-fold CV, calibration, F2 tuning, SHAP & subgroup audit
├── debate_engine.py              # Backend inference, schema validation & SHAP driver extractor
├── stroke_debate_bundle.joblib   # Serialized calibrated models, thresholds & SHAP explainers
├── app.py                        # 4-tab Streamlit UI (Debate Board, What-If, Batch CSV, EDA)
└── Health.csv                    # Clinical stroke dataset (5,110 records, 4.87% stroke prevalence)
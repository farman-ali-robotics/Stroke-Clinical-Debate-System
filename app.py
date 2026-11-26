import numpy as np
import pandas as pd
import streamlit as st

from debate_engine import predict_patient_debate as _real_predict_debate

st.set_page_config(
    page_title="Stroke Clinical Debate System",
    layout="wide",
)

FEATURE_COLUMNS = [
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

TIER_STYLES = {
    "GREEN": ("#e8f5e9", "#2e7d32", "Routine Annual Follow-Up"),
    "AMBER": ("#fff8e1", "#e65100", "Priority Nurse / Doctor Review"),
    "RED": ("#ffebee", "#c62828", "Immediate Clinical Referral"),
}

TIER_PRIORITY = {"RED": 0, "AMBER": 1, "GREEN": 2}


def build_input_df(
    gender,
    age,
    hypertension,
    heart_disease,
    ever_married,
    work_type,
    residence_type,
    avg_glucose_level,
    bmi,
    smoking_status,
):
    return pd.DataFrame(
        [
            {
                "gender": str(gender),
                "age": float(age),
                "hypertension": int(hypertension),
                "heart_disease": int(heart_disease),
                "ever_married": str(ever_married),
                "work_type": str(work_type),
                "Residence_type": str(residence_type),
                "avg_glucose_level": float(avg_glucose_level),
                "bmi": float(bmi) if pd.notna(bmi) else np.nan,
                "smoking_status": str(smoking_status),
            }
        ],
        columns=FEATURE_COLUMNS,
    )


@st.cache_data(show_spinner=False)
def _cached_debate_from_dict(patient_dict: dict) -> dict:
    clean_dict = dict(patient_dict)
    if clean_dict.get("bmi") is None:
        clean_dict["bmi"] = np.nan
    df = pd.DataFrame([clean_dict], columns=FEATURE_COLUMNS)
    return _real_predict_debate(df)


def predict_patient_debate(input_df: pd.DataFrame) -> dict:
    row_dict = input_df.iloc[0].to_dict()
    if pd.isna(row_dict.get("bmi")):
        row_dict["bmi"] = None
    return _cached_debate_from_dict(row_dict)


def render_triage_banner(result):
    tier = result["final_triage_tier"]
    bg, accent, label = TIER_STYLES[tier]
    imputed_note = " | BMI imputed via KNN" if result["bmi_was_imputed"] else ""

    st.markdown(
        f"""
        <div style="background:{bg}; border-left:6px solid {accent}; padding:16px 20px; border-radius:6px; margin-bottom:16px;">
            <div style="font-size:13px; font-weight:700; color:{accent}; letter-spacing:0.5px;">
                {tier} TRIAGE — {label.upper()}{imputed_note}
            </div>
            <div style="font-size:24px; font-weight:700; color:#111; margin:4px 0;">
                {result['consensus_status']} &nbsp;·&nbsp; Ensemble Risk: {result['ensemble_risk_pct']}%
            </div>
            <div style="font-size:15px; color:#333;">{result['clinical_action']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_specialist_cards(panel_votes):
    cols = st.columns(3)
    for col, (model_name, info) in zip(cols, panel_votes.items()):
        vote = info["vote"]
        badge_bg = "#fdecea" if vote == "YES" else "#e8f5e9"
        badge_fg = "#c62828" if vote == "YES" else "#2e7d32"
        cutoff_text = f"Cutoff: {info['threshold_pct']}%" if "threshold_pct" in info else ""

        drivers_html = "".join(
            f"<li style='margin:4px 0;'><code>{d['feature']}</code>: <b>{d['impact']}</b></li>"
            for d in info["top_drivers"]
        )

        with col:
            st.markdown(
                f"""
                <div style="border:1px solid #e0e0e0; border-radius:8px; padding:16px; background:#ffffff;">
                    <div style="font-size:16px; font-weight:700; color:#111;">{model_name}</div>
                    <div style="font-size:13px; color:#666; margin-bottom:12px;">{info['role']}</div>
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                        <span style="background:{badge_bg}; color:{badge_fg}; padding:4px 12px; border-radius:99px; font-weight:700; font-size:13px;">
                            VOTE: {vote}
                        </span>
                        <div style="text-align:right;">
                            <div style="font-size:20px; font-weight:700; color:#111; line-height:1.1;">{info['risk_pct']}%</div>
                            <div style="font-size:11px; color:#666;">{cutoff_text}</div>
                        </div>
                    </div>
                    <div style="font-size:12px; font-weight:600; color:#555; text-transform:uppercase;">Top Risk Drivers (SHAP)</div>
                    <ul style="padding-left:18px; margin:6px 0 0 0; font-size:13px; color:#222;">
                        {drivers_html}
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


st.sidebar.title("Patient Intake")
st.sidebar.caption("10-feature clinical screening profile")

gender = st.sidebar.radio("Gender", ["Male", "Female"], horizontal=True)
age = st.sidebar.slider("Age (years)", min_value=0.08, max_value=100.0, value=62.0, step=0.5)
hypertension_ui = st.sidebar.radio("Hypertension", ["No", "Yes"], index=1, horizontal=True)
heart_disease_ui = st.sidebar.radio("Heart Disease", ["No", "Yes"], index=0, horizontal=True)
ever_married = st.sidebar.radio("Ever Married", ["Yes", "No"], horizontal=True)
work_type = st.sidebar.selectbox(
    "Work Type",
    ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
)
residence_type = st.sidebar.radio("Residence Type", ["Urban", "Rural"], horizontal=True)
avg_glucose = st.sidebar.number_input(
    "Average Glucose Level (mg/dL)",
    min_value=50.0,
    max_value=300.0,
    value=195.0,
    step=1.0,
)
bmi_not_measured = st.sidebar.checkbox("BMI Not Measured")
bmi_input = st.sidebar.slider(
    "BMI",
    min_value=10.0,
    max_value=98.0,
    value=29.4,
    step=0.1,
    disabled=bmi_not_measured,
)
smoking_status = st.sidebar.selectbox(
    "Smoking Status",
    ["formerly smoked", "never smoked", "smokes", "Unknown"],
)

patient_df = build_input_df(
    gender=gender,
    age=age,
    hypertension=1 if hypertension_ui == "Yes" else 0,
    heart_disease=1 if heart_disease_ui == "Yes" else 0,
    ever_married=ever_married,
    work_type=work_type,
    residence_type=residence_type,
    avg_glucose_level=avg_glucose,
    bmi=np.nan if bmi_not_measured else bmi_input,
    smoking_status=smoking_status,
)

baseline_result = predict_patient_debate(patient_df)

st.title("Stroke Clinical Debate System")
st.caption("Multi-paradigm decision-support screening tool. Not a standalone medical diagnosis.")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Clinical Debate & Triage",
        "What-If Simulator",
        "Batch Clinic Roster",
        "Cohort EDA & Benchmarks",
    ]
)

with tab1:
    render_triage_banner(baseline_result)
    st.subheader("3-Specialist Debate Panel")
    render_specialist_cards(baseline_result["panel_votes"])

with tab2:
    st.subheader("Lifestyle & Clinical Intervention Simulator")
    left, right = st.columns([1, 1.3])

    with left:
        st.markdown("**Locked Non-Modifiable Profile**")
        st.write(
            f"Age: **{age}** · Gender: **{gender}** · "
            f"Ever Married: **{ever_married}** · Heart Disease: **{heart_disease_ui}**"
        )
        st.divider()
        st.markdown("**Modifiable Clinical Levers**")

        sim_glucose = st.slider(
            "Target Glucose Level (mg/dL)",
            min_value=50.0,
            max_value=300.0,
            value=float(avg_glucose),
            step=1.0,
        )
        sim_bmi_missing = st.checkbox("Target BMI Not Measured", value=bmi_not_measured)
        sim_bmi = st.slider(
            "Target BMI",
            min_value=10.0,
            max_value=98.0,
            value=float(bmi_input),
            step=0.1,
            disabled=sim_bmi_missing,
        )
        sim_htn = st.radio(
            "Hypertension Controlled?",
            ["Hypertensive (Yes)", "Controlled (No)"],
            index=0 if hypertension_ui == "Yes" else 1,
        )
        smoking_options = ["formerly smoked", "never smoked", "smokes", "Unknown"]
        sim_smoking = st.selectbox(
            "Target Smoking Status",
            smoking_options,
            index=smoking_options.index(smoking_status),
        )

    sim_df = build_input_df(
        gender=gender,
        age=age,
        hypertension=1 if sim_htn == "Hypertensive (Yes)" else 0,
        heart_disease=1 if heart_disease_ui == "Yes" else 0,
        ever_married=ever_married,
        work_type=work_type,
        residence_type=residence_type,
        avg_glucose_level=sim_glucose,
        bmi=np.nan if sim_bmi_missing else sim_bmi,
        smoking_status=sim_smoking,
    )
    sim_result = predict_patient_debate(sim_df)
    risk_delta = round(sim_result["ensemble_risk_pct"] - baseline_result["ensemble_risk_pct"], 1)

    with right:
        c1, c2 = st.columns(2)
        c1.metric(
            "Baseline Risk",
            f"{baseline_result['ensemble_risk_pct']}%",
            baseline_result["final_triage_tier"],
            delta_color="off",
        )
        c2.metric(
            "Simulated Risk",
            f"{sim_result['ensemble_risk_pct']}%",
            f"{risk_delta:+.1f}%",
            delta_color="inverse",
        )
        render_triage_banner(sim_result)
        render_specialist_cards(sim_result["panel_votes"])

with tab3:
    st.subheader("Batch Clinic Roster Triage")

    sample_roster = pd.DataFrame(
        [
            ["Male", 74.0, 1, 1, "Yes", "Private", "Urban", 228.5, 31.2, "formerly smoked"],
            ["Female", 58.0, 1, 0, "Yes", "Self-employed", "Rural", 182.0, np.nan, "never smoked"],
            ["Female", 34.0, 0, 0, "Yes", "Govt_job", "Urban", 89.4, 23.1, "never smoked"],
            ["Male", 66.0, 0, 1, "Yes", "Private", "Rural", 210.0, 34.5, "smokes"],
        ],
        columns=FEATURE_COLUMNS,
    )

    st.download_button(
        "Download Sample Clinic CSV Template",
        data=sample_roster.to_csv(index=False).encode("utf-8"),
        file_name="sample_clinic_roster.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Clinic Roster (.csv)", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        cleaned_df = raw_df.drop(columns=[c for c in ["id", "stroke"] if c in raw_df.columns])
        missing_cols = [c for c in FEATURE_COLUMNS if c not in cleaned_df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
        else:
            batch_df = cleaned_df[FEATURE_COLUMNS].copy()
            records = []

            for idx, row in batch_df.iterrows():
                single_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
                res = predict_patient_debate(single_df)
                votes = res["panel_votes"]
                records.append(
                    {
                        "row_id": idx + 1, # type: ignore
                        "triage_tier": res["final_triage_tier"],
                        "consensus": res["consensus_status"],
                        "ensemble_risk_pct": res["ensemble_risk_pct"],
                        "lr_vote": votes["Logistic Regression"]["vote"],
                        "xgb_vote": votes["XGBoost"]["vote"],
                        "mlp_vote": votes["Neural Network (MLP)"]["vote"],
                        "bmi_imputed": res["bmi_was_imputed"],
                        "clinical_action": res["clinical_action"],
                        **row.to_dict(),
                    }
                )

            triage_df = pd.DataFrame(records)
            triage_df["_rank"] = triage_df["triage_tier"].map(TIER_PRIORITY)
            triage_df = triage_df.sort_values(
                by=["_rank", "ensemble_risk_pct"], ascending=[True, False]
            ).drop(columns=["_rank"])

            st.dataframe(triage_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Prioritized Triage Roster (.csv)",
                data=triage_df.to_csv(index=False).encode("utf-8"),
                file_name="prioritized_triage_roster.csv",
                mime="text/csv",
            )

with tab4:
    st.subheader("Cohort EDA Highlights")
    eda_col1, eda_col2 = st.columns(2)

    with eda_col1:
        st.markdown("**Stroke Prevalence by Age Bracket (%)**")
        age_eda = pd.DataFrame(
            {"Stroke Rate (%)": [0.4, 4.1, 13.8]},
            index=["<45", "45–65", ">65"],
        )
        st.bar_chart(age_eda)

    with eda_col2:
        st.markdown("**Comorbidity Stroke Rate (%)**")
        comorb_eda = pd.DataFrame(
            {"Stroke Rate (%)": [3.9, 13.3, 17.0]},
            index=["No HTN / HD", "Hypertension", "Heart Disease"],
        )
        st.bar_chart(comorb_eda)

    st.info(
        "Dataset prevalence is 4.87% stroke cases, with ~30% 'Unknown' smoking status concentrated "
        "among younger patients. Because a trivial all-negative classifier achieves ~95.1% accuracy, "
        "evaluation prioritizes PR-AUC, Recall (Sensitivity), and F2-Score over raw accuracy."
    )

    st.subheader("5-Fold Stratified CV Model Benchmarks (Training Set)")
    benchmark_df = pd.DataFrame(
        [
            ["Logistic Regression (Class Weighted)", 0.2220, 0.8537, 0.7942, 0.1419, 0.4136],
            ["XGBoost (Class Weighted)", 0.2039, 0.8128, 0.5527, 0.1462, 0.3551],
            ["MLP NeuralNet + SMOTE", 0.1575, 0.7961, 0.3569, 0.1472, 0.2752],
            ["Random Forest (Weighted Benchmark)", 0.2041, 0.8360, 0.8092, 0.1315, 0.3980],
        ],
        columns=["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision", "F2-Score"],
    )
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

    st.subheader("Calibrated Debate Panel Performance (Untouched 20% Test Set)")
    test_benchmark_df = pd.DataFrame(
        [
            ["Logistic Regression (9.5% Cutoff)", 0.2304, 0.8369, 0.6600, 0.1875, 0.4388],
            ["XGBoost (6.9% Cutoff)", 0.1889, 0.8224, 0.7600, 0.1583, 0.4318],
            ["Neural Network MLP (5.8% Cutoff)", 0.1530, 0.7639, 0.4800, 0.1137, 0.2920],
            ["Debate Panel (2+ Majority Votes)", 0.2220, 0.8314, 0.7400, 0.1888, 0.4672],
        ],
        columns=["Model / Ensemble", "PR-AUC", "ROC-AUC", "Recall", "Precision", "F2-Score"],
    )
    st.dataframe(test_benchmark_df, use_container_width=True, hide_index=True)
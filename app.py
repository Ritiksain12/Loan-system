"""CreditWise: loan approval predictor (Streamlit app)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "loan_model.joblib"

PRESETS = {
    "Strong applicant": dict(
        Applicant_Income=15000, Coapplicant_Income=6000, Employment_Status="Salaried", Age=38,
        Marital_Status="Married", Dependents=1, Credit_Score=760, Existing_Loans=1, DTI_Ratio=0.20,
        Savings=12000, Collateral_Value=30000, Loan_Amount=15000, Loan_Term=36, Loan_Purpose="Home",
        Property_Area="Urban", Education_Level="Graduate", Employer_Category="Government"),
    "Risky applicant": dict(
        Applicant_Income=4000, Coapplicant_Income=500, Employment_Status="Contract", Age=26,
        Marital_Status="Single", Dependents=3, Credit_Score=590, Existing_Loans=3, DTI_Ratio=0.52,
        Savings=800, Collateral_Value=2000, Loan_Amount=30000, Loan_Term=60, Loan_Purpose="Personal",
        Property_Area="Rural", Education_Level="Not Graduate", Employer_Category="Private"),
}


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Same engineered features as in the notebook (row-wise, no leakage)."""
    d = d.copy()
    d["Total_Income"] = d["Applicant_Income"] + d["Coapplicant_Income"]
    d["Loan_to_Income"] = d["Loan_Amount"] / (d["Total_Income"] + 1)
    d["Monthly_Payment"] = d["Loan_Amount"] / d["Loan_Term"]
    d["Savings_to_Loan"] = d["Savings"] / d["Loan_Amount"]
    d["Collateral_to_Loan"] = d["Collateral_Value"] / d["Loan_Amount"]
    return d


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[k] = v


st.set_page_config(page_title="CreditWise: Loan Approval", page_icon="🏦", layout="wide")
st.title("🏦 CreditWise: Loan Approval Predictor")
st.caption("Enter an application and the model estimates its approval probability. "
           "Tuned XGBoost trained on 950 applications (test ROC-AUC ≈ 0.985). Decision support only, not a final decision.")

art = load_artifact()
model, threshold = art["model"], art["threshold"]

if "init" not in st.session_state:
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()
    st.session_state["init"] = True

st.selectbox("Load an example application", list(PRESETS), key="preset", on_change=apply_preset)

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Income and credit")
    st.number_input("Applicant income", 2000, 20000, step=500, key="Applicant_Income")
    st.number_input("Co-applicant income", 0, 10000, step=250, key="Coapplicant_Income")
    st.slider("Credit score", 550, 799, key="Credit_Score")
    st.slider("Debt-to-income (DTI) ratio", 0.10, 0.60, step=0.01, key="DTI_Ratio")
    st.slider("Existing loans", 0, 4, key="Existing_Loans")
    st.number_input("Savings", 0, 20000, step=500, key="Savings")
with c2:
    st.subheader("Loan details")
    st.number_input("Loan amount", 1000, 40000, step=500, key="Loan_Amount")
    st.select_slider("Loan term (months)", options=[12, 24, 36, 48, 60, 72, 84], key="Loan_Term")
    st.selectbox("Loan purpose", ["Home", "Car", "Education", "Business", "Personal"], key="Loan_Purpose")
    st.number_input("Collateral value", 0, 50000, step=500, key="Collateral_Value")
    st.selectbox("Property area", ["Urban", "Semiurban", "Rural"], key="Property_Area")
with c3:
    st.subheader("Applicant profile")
    st.selectbox("Employment status", ["Salaried", "Self-employed", "Contract", "Unemployed"], key="Employment_Status")
    st.selectbox("Employer category", ["Government", "MNC", "Private", "Business", "Unemployed"], key="Employer_Category")
    st.selectbox("Education level", ["Graduate", "Not Graduate"], key="Education_Level")
    st.selectbox("Marital status", ["Married", "Single"], key="Marital_Status")
    st.slider("Age", 21, 59, key="Age")
    st.slider("Dependents", 0, 3, key="Dependents")

if st.button("Predict approval", type="primary"):
    raw = {k: st.session_state[k] for k in PRESETS["Strong applicant"]}
    row = pd.DataFrame([raw])
    if art["use_engineered_features"]:
        row = add_features(row)
    row = row[art["feature_columns"]]

    prob = float(model.predict_proba(row)[:, 1][0])
    approve = prob >= threshold

    m1, m2, m3 = st.columns(3)
    m1.metric("Approval probability", f"{prob:.1%}")
    m2.metric("Decision threshold", f"{threshold:.2f}")
    m3.metric("Recommendation", "Approve" if approve else "Reject / manual review")
    st.progress(min(max(prob, 0.0), 1.0))
    if approve:
        st.success("The profile looks strong. Recommend approval, subject to the lender's normal checks.")
    else:
        st.warning("The profile looks risky. Recommend rejection or manual review by an underwriter.")

    try:
        import shap
        pre, clf = model.named_steps["preprocess"], model.named_steps["model"]
        names = pre.get_feature_names_out()
        X_t = pd.DataFrame(pre.transform(row), columns=names)
        sv = pd.Series(shap.TreeExplainer(clf).shap_values(X_t)[0], index=names)
        top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(6)
        st.subheader("What drove this recommendation")
        st.caption("SHAP values for this application (positive = pushes towards approval).")
        st.bar_chart(top.rename("Effect on approval").sort_values())
    except Exception:
        pass

with st.expander("About this model and responsible use"):
    st.markdown(
        "- **Data:** 950 loan applications (50 rows with a missing label were dropped); 31% were approved.\n"
        "- **Model:** XGBoost in a scikit-learn pipeline, tuned with randomized search and 5-fold cross-validation.\n"
        "- **Gender is not used.** It was removed after showing it added no predictive value.\n"
        "- **Age and marital status are still used.** A real lending system would need legal and fairness review of these.\n"
        "- **Limitations:** the dataset looks clean and largely synthetic, so probabilities are often close to 0% or 100% and are not calibrated; the test set was small (190 rows). "
        "This is a portfolio project, not a production credit-scoring tool."
    )

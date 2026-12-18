from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data import FEATURES, prepare_features, load_data

MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
IMPORTANCE_PATH = ROOT / "artifacts" / "feature_importance.csv"
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

st.set_page_config(page_title="Telco Customer Churn", page_icon="📉", layout="wide")
st.title("Customer Churn Prediction")
st.caption("Telco customer analytics • Machine Learning decision support")

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.warning("The model has not been trained yet. Run `python -m src.train` from the project folder, then refresh this page.")
    st.stop()

model = joblib.load(MODEL_PATH)
metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
best_name = metrics_data["best_model"]
best_metrics = metrics_data["models"][best_name]

overview, predict_tab, batch_tab, insights_tab = st.tabs(
    ["Overview", "Single customer prediction", "Batch predictions", "Model insights"]
)

def retention_actions(row, probability):
    actions = []
    if row.get("Contract") == "Month-to-month":
        actions.append("Offer a suitable longer-term plan with transparent pricing and no-pressure comparison.")
    if float(row.get("tenure", 0)) <= 12:
        actions.append("Prioritize early-life onboarding and a proactive satisfaction check-in.")
    if row.get("TechSupport") == "No" and row.get("InternetService") != "No":
        actions.append("Offer a support check-in and explain available technical-support options.")
    if row.get("PaymentMethod") == "Electronic check":
        actions.append("Ask whether the customer would prefer another convenient payment option.")
    if float(row.get("MonthlyCharges", 0)) >= 80:
        actions.append("Review the customer's plan and explain lower-cost options that still meet their needs.")
    if not actions:
        actions.append("Contact the customer to understand their experience before proposing a retention offer.")
    if probability >= 0.70:
        actions.insert(0, "High predicted risk: prioritize a timely, personalized service check-in.")
    elif probability >= 0.40:
        actions.insert(0, "Moderate predicted risk: monitor the account and consider a proactive check-in.")
    else:
        actions.insert(0, "Lower predicted risk: continue normal service-quality monitoring.")
    return actions

with overview:
    st.subheader("Dataset overview")
    df = load_data(DATA_PATH)
    total = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{total:,}")
    c2.metric("Churned", f"{churned:,}")
    c3.metric("Churn rate", f"{churned/total:.1%}")
    c4.metric("Selected model", best_name)
    st.info("The dataset is a historical sample. Dashboard predictions are model estimates, not certainty about an individual customer's future.")
    st.subheader("Churn distribution")
    st.bar_chart(df["Churn"].value_counts())
    st.subheader("Sample records")
    st.dataframe(df.head(10), use_container_width=True)

with predict_tab:
    st.subheader("Predict churn for one customer")
    with st.form("customer_form"):
        left, right = st.columns(2)
        with left:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has partner?", ["Yes", "No"])
            dependents = st.selectbox("Has dependents?", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
        with right:
            device = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
            tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            total_charges = st.number_input(
                "Total charges", min_value=0.0, max_value=20000.0,
                value=float(tenure * monthly), step=10.0
            )
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total_charges,
        }])
        customer = prepare_features(customer)
        probability = float(model.predict_proba(customer)[0, 1])
        label = "Higher predicted churn risk" if probability >= 0.50 else "Lower predicted churn risk"
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.write(f"**Prediction at 0.50 threshold:** {label}")
        st.progress(probability)
        st.subheader("Suggested retention actions")
        for action in retention_actions(customer.iloc[0].to_dict(), probability):
            st.write(f"- {action}")

with batch_tab:
    st.subheader("Score a customer CSV")
    st.write("Upload a CSV containing the Telco feature columns. `customerID` is optional; `Churn` is not needed.")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [column for column in FEATURES if column not in batch.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            X_batch = prepare_features(batch)
            probs = model.predict_proba(X_batch)[:, 1]
            result = batch.copy()
            result["churn_probability"] = probs
            result["predicted_churn"] = (probs >= 0.50).astype(int)
            result["risk_band"] = pd.cut(
                probs, bins=[-0.001, 0.40, 0.70, 1.001],
                labels=["Lower", "Moderate", "Higher"]
            )
            st.dataframe(result, use_container_width=True)
            st.download_button(
                "Download scored customers",
                result.to_csv(index=False).encode("utf-8"),
                file_name="customer_churn_predictions.csv",
                mime="text/csv"
            )

with insights_tab:
    st.subheader("Model performance on the held-out test set")
    cols = st.columns(5)
    for col, key, label in zip(
        cols, ["accuracy", "precision", "recall", "f1", "roc_auc"],
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    ):
        col.metric(label, f"{best_metrics[key]:.3f}")
    st.caption("Metrics are calculated on a stratified 20% test split. The default classification threshold is 0.50.")
    st.subheader("Compare all trained models")
    comparison = pd.DataFrame(metrics_data["models"]).T[
        ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    ]
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)
    st.subheader("Permutation feature importance")
    if IMPORTANCE_PATH.exists():
        imp = pd.read_csv(IMPORTANCE_PATH).head(15).sort_values("importance_mean")
        st.bar_chart(imp.set_index("feature")["importance_mean"])
        st.caption("Permutation importance measures how much test ROC-AUC changes when a feature is shuffled. It indicates predictive usefulness, not causation.")
    else:
        st.info("Feature importance will appear after training finishes.")

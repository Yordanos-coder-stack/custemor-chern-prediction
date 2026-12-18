from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def load_data(path=DEFAULT_DATA_PATH):
    """Load the original Telco CSV without modifying the source file."""
    return pd.read_csv(path)

def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model-ready raw columns; numeric conversion is safe for blank TotalCharges."""
    data = frame.copy()
    data = data.drop(columns=[ID_COLUMN, TARGET], errors="ignore")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    return data[FEATURES]

def split_features_target(frame: pd.DataFrame):
    X = prepare_features(frame)
    y = frame[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return X, y

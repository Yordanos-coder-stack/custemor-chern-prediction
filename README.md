# Customer Churn Prediction

An end-to-end machine-learning project using the IBM Telco Customer Churn dataset supplied with this project. It trains Logistic Regression, Random Forest, and XGBoost models, compares their performance, calculates permutation feature importance, and provides a Streamlit dashboard for single-customer and batch predictions.

## 1. Project structure

```text
customer_churn_prediction/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── eda.py
│   └── train.py
├── artifacts/                 # generated after model training
│   ├── best_model.joblib
│   ├── metrics.json
│   └── feature_importance.csv
├── reports/                   # generated charts and test predictions
└── models/                    # reserved for future model versions
```

## 2. Environment setup (Windows PowerShell)

Open PowerShell in this project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Python 3.12 is not installed, use a supported Python version from 3.10 to 3.12. A separate virtual environment is recommended.

## 3. Run exploratory data analysis

```powershell
python -m src.eda
```

Charts are saved in `reports/`.

## 4. Train and compare models

```powershell
python -m src.train
```

The script:
- makes a stratified 80/20 train/test split;
- preprocesses numeric and categorical columns within each model pipeline;
- trains Logistic Regression, Random Forest, and XGBoost;
- reports accuracy, precision, recall, F1, ROC-AUC, and PR-AUC;
- selects the model with the highest test ROC-AUC;
- saves the fitted model, metrics, feature importance, and test predictions.

The test set is used for comparison and is not used to fit the models. For a production-grade evaluation, add cross-validation and a final untouched external/time-based validation set.

## 5. Launch the Streamlit dashboard

After training:

```powershell
python -m streamlit run app.py
```

The dashboard includes:
- dataset overview;
- single-customer churn probability;
- retention suggestions based on customer attributes;
- batch CSV scoring and download;
- model comparison and permutation feature importance.

## 6. Important modeling notes

- `customerID` is an identifier and is excluded from model features.
- `TotalCharges` is converted from text to numeric; blank values become missing and are imputed within the pipeline.
- The churn target is encoded as `Yes = 1`, `No = 0`.
- The default prediction threshold is 0.50. A business may choose a different threshold after considering retention capacity and the cost of false positives versus missed churners.
- Feature importance is predictive association, not proof of causation.
- Retention suggestions are rule-based examples, not experimentally validated interventions. Validate offers with business teams before deployment.
- Do not use model output as the sole basis for decisions that materially affect customers.

## 7. Suggested learning sequence

1. Read `src/data.py` and understand the target and feature columns.
2. Run `python -m src.eda`; inspect the generated charts.
3. Read `src/train.py`; understand train/test splitting, preprocessing pipelines, and evaluation metrics.
4. Train the models and compare recall, precision, ROC-AUC, and PR-AUC.
5. Open `artifacts/feature_importance.csv` and interpret the most useful features.
6. Launch `app.py`; try different customer profiles and upload a batch CSV.
7. Improve the project with threshold tuning, cross-validation, SHAP, tests, and deployment.

## Dataset

The CSV included in `data/` is the dataset uploaded for this project. Keep its original rows and columns unchanged; preprocessing occurs in code.

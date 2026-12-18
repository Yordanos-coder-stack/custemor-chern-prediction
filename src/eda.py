from pathlib import Path
import sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_data

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def main():
    df = load_data()

    churn_counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_counts.plot(kind="bar", ax=ax)
    ax.set_title("Customer churn distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of customers")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(REPORTS / "churn_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, group in df.groupby("Churn"):
        ax.hist(group["tenure"], bins=30, alpha=0.55, label=label)
    ax.set_title("Customer tenure by churn status")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Number of customers")
    ax.legend(title="Churn")
    fig.tight_layout()
    fig.savefig(REPORTS / "tenure_by_churn.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    df.boxplot(column="MonthlyCharges", by="Churn", ax=ax)
    fig.suptitle("")
    ax.set_title("Monthly charges by churn status")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Monthly charges")
    fig.tight_layout()
    fig.savefig(REPORTS / "monthly_charges_by_churn.png", dpi=160)
    plt.close(fig)

    contract_table = df.groupby(["Contract", "Churn"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    contract_table.plot(kind="bar", ax=ax)
    ax.set_title("Churn by contract type")
    ax.set_xlabel("Contract")
    ax.set_ylabel("Number of customers")
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(REPORTS / "contract_by_churn.png", dpi=160)
    plt.close(fig)

    print(f"EDA charts saved to {REPORTS}")


if __name__ == "__main__":
    main()

"""Central configuration, paths, schema definitions, and experimental constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DAILY_PARQUET_DIR = PROCESSED_DATA_DIR / "daily"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
REPORTS_DIR = OUTPUTS_DIR / "reports"
APP_ASSETS_DIR = PROJECT_ROOT / "app" / "assets"

# User-provided IBM Synthetic AML Dataset (Dataset A - 45M Transactions, Feb 2021)
RAW_AML_ARCHIVE = RAW_DATA_DIR / "trans_3000p2_list.txt.bz2"
ML_DATASET_PARQUET = PROCESSED_DATA_DIR / "aml_chronological_sample.parquet"

DATASET_NAME = "IBM Synthetic AML Dataset (Dataset A - 45M Transactions, Feb 2021)"
DATASET_SOURCE_NOTE = (
    "Provided by user at /Users/ashu/Downloads/AML-data-public/Dataset_A-45M_Transactions (Feb 2021)/"
    "trans_3000p2_list.txt.bz2 as an explicit alternative to the Kaggle IEEE-CIS Fraud Detection dataset."
)

# Notice the raw CSV header repeats "Account" twice (From Account and To Account).
RAW_COLUMNS = [
    "Timestamp",
    "From Bank",
    "From Account",
    "To Bank",
    "To Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

RAW_HEADER_EXPECTED = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

NA_VALUES = ["(null)", "null", "NULL", ""]

TIME_COLUMN = "Timestamp"
EPOCH_COLUMN = "epoch_sec"
TARGET_COLUMN = "Is Laundering"

PAYMENT_FORMATS = [
    "ACH",
    "Bitcoin",
    "Cash",
    "Cheque",
    "Credit Card",
    "Reinvestment",
    "Wire",
]

CURRENCIES = [
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
]

RANDOM_STATE = 42

# Chronological split proportions (70% train / 15% val / 15% test)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# Temporal window count for held-out test set evaluation (Experiment C)
NUM_TEMPORAL_WINDOWS = 5

# Statistical drift thresholds (Experiment D)
PSI_LOW_THRESHOLD = 0.10
PSI_HIGH_THRESHOLD = 0.25
KS_ALPHA = 0.01
CHI2_ALPHA = 0.01

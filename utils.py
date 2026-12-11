"""Shared definitions for the credit-card fraud notebooks.

Used by submission.ipynb (and mirrored by credit_fraud_detection.ipynb) so that the final
model is trained on exactly the same features and settings that were validated.
"""
from pathlib import Path

DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"
FIG_DIR = Path("figures")

ID_COL = "id"
TARGET = "is_fraud"

# Dropped from every model: its origin (before or after the fraud decision) is unverified,
# so it could leak the label. See section 5.6 of credit_fraud_detection.ipynb.
EXCLUDED_FEATURES = ["is_ai_generated_scam_attempt"]

NUMERIC_COLS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
]
TEXT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch",
]
FEATURE_COLS = NUMERIC_COLS + TEXT_COLS + BOOL_COLS  # 23 model inputs

# CatBoost settings used in the validated model (credit_fraud_detection.ipynb, section 7).
CATBOOST_PARAMS = dict(
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
)
# Validation run: 500 iterations allowed, best validation AUC at iteration index 498,
# i.e. 499 trees. The final model uses that many trees on all of train.csv.
FINAL_ITERATIONS = 499


def prepare_features(df):
    """Return the 23 model inputs as a DataFrame: booleans as 0/1, text columns untouched."""
    X = df[FEATURE_COLS].copy()
    X[BOOL_COLS] = X[BOOL_COLS].astype(int)
    return X

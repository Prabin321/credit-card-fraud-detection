# Data

The dataset is **not** stored in this repository (Kaggle competition data should not be redistributed).

## Download

1. Create a free Kaggle account and accept the rules on the
   [Playground Series S6E11 competition page](https://www.kaggle.com/competitions/playground-series-s6e11).
2. Download the files, either from the **Data** tab or with the Kaggle CLI:

```bash
pip install kaggle                      # needs your API token in ~/.kaggle/kaggle.json
kaggle competitions download -c playground-series-s6e11 -p data/
unzip data/playground-series-s6e11.zip -d data/
```

## Expected layout

```
data/
├── train.csv              # 699,960 rows x 26 columns (id, 24 features, is_fraud)
├── test.csv               # unlabeled rows to predict (same columns, no is_fraud)
└── sample_submission.csv  # format of the submission file
```

`credit_fraud_detection.ipynb` uses only `train.csv`; `submission.ipynb` also uses `test.csv` and `sample_submission.csv`.

## Column overview

| Group | Columns |
|---|---|
| Identifier (dropped) | `id` |
| Numerical (13) | `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes` |
| Text categorical (5) | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| Boolean flags (6) | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` (excluded from models, see README) |
| Target | `is_fraud` (1 = fraud, 1.67% of rows) |

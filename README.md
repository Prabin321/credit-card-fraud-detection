![Credit Card Fraud Detection logo](images/project-logo.png)

# Credit Card Fraud Detection

This repository holds an attempt to apply gradient-boosted trees (CatBoost), with a Logistic Regression baseline, to predict fraudulent credit card transactions using data from the [Kaggle Playground Series S6E11 challenge](https://www.kaggle.com/competitions/playground-series-s6e11).

## Overview

The challenge is to predict the probability that a card transaction is fraudulent from 24 transaction, card, customer and device features (23 are used; see the note under Data); only 1.67% of the 699,960 labeled transactions are fraud, so accuracy is meaningless (always answering "legitimate" is 98.33% accurate) and models have to be judged on how well they rank and catch the rare fraud class. A CatBoost model reached a ROC-AUC of 0.9416 and an average precision of 0.4862 on the validation split, against 0.9377 and 0.4667 for a Logistic Regression baseline, and 0.9412 and 0.4997 on a separate held-out 20% of the labeled data; at a probability threshold of 0.3 it catches 40.1% of fraud with 60.7% precision, so about 60% of fraud is still missed. I explored the data, found that a handful of risk signals (merchant risk score, velocity score, CVV retries, missing authentication, IP-country mismatch, foreign transaction) carry most of the signal, left out one feature that may leak the label, compared the two models on a stratified train/validation/test split, and picked the decision threshold on validation data only. `submission.ipynb` retrains the model on all labeled rows and writes a submission file in Kaggle's format; submitted after the competition deadline, it scored a ROC-AUC (the competition's metric) of 0.9430 on the public and 0.9407 on the private leaderboard, in line with the local test result.

## Data

* **Source:** [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) (synthetic data generated for the competition). The data is not stored here; see [How to reproduce](#how-to-reproduce-your-results) and [`data/README.md`](data/README.md).
* **Format and size:** `train.csv`, 699,960 rows × 26 columns: `id`, 24 features, and the target `is_fraud`.
* **Features:** 13 numerical (e.g. `amount_usd`, `velocity_score`, `merchant_risk_score`), 5 text categorical (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`) and 6 boolean flags (e.g. `used_vpn`, `ip_country_mismatch`). **Note: 24 features are in the file, but the models use 23 of them, and only 5 of the 6 boolean flags.** The sixth flag, `is_ai_generated_scam_attempt`, is deliberately excluded because it may leak the label (explained under *Preprocessing and clean-up*), which is why later sections say 5 booleans and 23 features.
* **Target:** `is_fraud` = 1 for fraud. Class balance: 688,271 legitimate (98.33%) and 11,689 fraud (1.67%).
* **Split:** stratified (so each part keeps 1.67% fraud), `random_state=42`:

| Part | Rows | Fraud rows | Purpose |
|---|---:|---:|---|
| Training (60%) | 419,976 | ≈ 7,013 | fit the models |
| Validation (20%) | 139,992 | 2,338 | compare models, choose threshold |
| Local test (20%) | 139,992 | 2,338 | one final evaluation |

### Preprocessing and clean-up

* **No missing values and no duplicate rows**, so nothing was imputed or removed.
* **Dropped `id`:** it only numbers the rows.
* **Dropped `is_ai_generated_scam_attempt`** (the sixth boolean flag, and the one unusual decision; this is why the models see 5 booleans and 23 features, not 6 and 24): when it is flagged, 15.2% of transactions are fraud versus 1.6% otherwise, which is suspiciously strong. If the flag is produced *after* a transaction has been judged fraudulent, using it would leak the answer into the model, and nothing in the data says when it is set, so it is excluded from every model (23 features remain). Testing the models with it is listed under future work.
* **Outliers kept:** `amount_usd` (median 27.25, maximum 6,872.69) and `account_balance_usd` (maximum 99,701.39) are strongly right-skewed. I did not clip them: large amounts are plausible for fraud, and the models cope with skew (standardizing for Logistic Regression, trees for CatBoost).
* **Logistic Regression only:** the 13 numerical features are standardized, the 5 text columns one-hot encoded (35 indicator columns), and the 5 booleans turned into 0/1, giving 53 inputs; scaler and encoder are fit on the training split only. **CatBoost** takes the 23 raw features and handles the text columns itself.

### Data visualization

All comparisons below use the fraud and legitimate classes separately, normalized so that the 1.67% / 98.33% imbalance does not distort them (histograms use `density=True` and identical bins for both classes). Full set of plots in `credit_fraud_detection.ipynb` section 5.

![Normalized per-class histograms of six features](figures/eda_key_feature_distributions.png)

* **`merchant_risk_score` (top left):** fraud is shifted to higher scores (peak near 40–50, a tail up to 80+) while legitimate transactions peak near 30.
* **`velocity_score` (top middle):** fraud sits at higher scores; legitimate transactions have a spike at 0 that fraud almost never has.
* **`cvv_retry_count` (top right):** about 92% of legitimate transactions have no CVV retry against about 51% of fraud; about 42% of fraud has exactly one retry.
* **`hours_since_last_txn` (bottom left):** fraud has somewhat more very short gaps since the previous transaction, but the classes overlap a lot.
* **`distance_from_home_km` and `day_of_week` (bottom middle and right):** the two classes are almost identical, so these features carry little signal on their own.

For categorical features, the percentage of each class falling in each category (a feature is informative when the two columns differ):

| Feature = value | % of legitimate | % of fraud |
|---|---:|---:|
| `auth_method` = No Authentication | 9.1 | 37.0 |
| `auth_method` = Biometric | 13.5 | 4.0 |
| `auth_method` = PIN | 22.2 | 11.4 |
| `is_new_merchant` = True | 14.8 | 43.2 |
| `ip_country_mismatch` = True | 1.4 | 16.0 |
| `is_foreign_transaction` = True | 1.5 | 13.0 |
| `billing_shipping_mismatch` = True | 1.1 | 10.1 |
| `used_vpn` = True | 3.2 | 13.3 |
| `merchant_category` = Gaming | 3.3 | 11.2 |
| `merchant_category` = Gift Cards | 1.3 | 5.9 |
| `merchant_category` = Crypto Exchange | 0.7 | 3.0 |
| `channel` = Online | 39.1 | 40.8 |
| `channel` = POS | 29.5 | 29.3 |

The story: fraud shows up where verification is weak (no authentication, new merchant, mismatched IP country or billing address, foreign transaction, VPN) and in riskier merchant types and busier card activity, while channel, device type, card type, and the day or hour of the transaction barely differ between classes (`channel` is shown as an example). No single feature separates the classes, so a model has to combine them.

## Problem formulation

* **Input:** the 23 features of one transaction. **Output:** the probability that it is fraud; a threshold turns it into a fraud / not-fraud flag.
* **Baseline, Logistic Regression** (scikit-learn, `max_iter=1000`): simple, fast and a fair reference point.
* **CatBoost** (gradient-boosted decision trees): chosen to capture non-linear effects and interactions between the risk signals, and because it takes the text columns directly. Settings: 500 trees at most, `depth=6`, `learning_rate=0.05`, log loss, validation AUC for early stopping (50 rounds), `random_seed=42`. These were set once, not tuned.
* **Threshold:** 0.1, 0.3 and 0.5 were compared on the validation set; 0.3 was chosen because it gave the best F1 for CatBoost, before the local test set was touched.

## Training

Training was short: CatBoost took about 2 minutes 14 seconds on CPU. Early stopping never triggered: the best validation iteration was 498 of 500 and validation AUC was still creeping up (0.9366 at tree 100, 0.9416 at tree 499), so more trees or tuning might help slightly. Difficulties and how I handled them: (1) the default 0.5 threshold finds only 27.5% of fraud with Logistic Regression, so I compared thresholds instead of relying on it; (2) the possible leak above, handled by excluding the feature; (3) training and validation ROC-AUC are close (CatBoost 0.9496 vs. 0.9416), so there was no serious overfitting to fix.

![CatBoost training curves: log loss and validation ROC-AUC per iteration](figures/catboost_training_curve.png)

## Performance comparison

**Metrics.** *ROC-AUC* (the competition's own metric): probability that a random fraud transaction gets a higher score than a random legitimate one. *Average precision (AP)*: area under the precision-recall curve, better than ROC-AUC for rare fraud (random scoring gives about 0.0167). *Precision, recall and F1* are for the fraud class at threshold 0.3.

| Model | Evaluated on | ROC-AUC | Avg. precision | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression (baseline) | Validation | 0.9377 | 0.4667 | 57.72% | 38.71% | 46.34% |
| CatBoost | Validation | 0.9416 | 0.4862 | 60.09% | 39.35% | 47.56% |
| **CatBoost** | **Local test** | **0.9412** | **0.4997** | **60.65%** | **40.08%** | **48.26%** |
| CatBoost, retrained on all of `train.csv` | Kaggle test set (public / private leaderboard) | 0.9430 / 0.9407 | – | – | – | – |

| ROC curves (validation) | Precision-recall curves (validation) |
|---|---|
| ![ROC curves](figures/model_comparison_roc_curve.png) | ![Precision-recall curves](figures/model_comparison_pr_curve.png) |

**What it means.** CatBoost beats the baseline at every threshold tried, but only modestly, and the local-test numbers match validation and the Kaggle scores (submitted after the deadline, so not ranked), so the result is stable. Both models rank fraud well (ROC-AUC about 0.94) yet catch few of them: on the local test set CatBoost found 937 of 2,338 fraud cases, raised 608 false alarms and missed 1,401. Per class, at threshold 0.3: fraud precision 60.65%, recall 40.08%, F1 48.26%; legitimate precision 98.99%, recall 99.56%. Lowering the threshold to 0.1 raises fraud recall to 61.4% but cuts precision to 33.2% (validation), so the right threshold depends on how many alerts investigators can handle. The most influential CatBoost features were `merchant_risk_score` (25.5% of importance), `velocity_score` (23.6%), `cvv_retry_count` (9.9%), `auth_method` (9.6%), `customer_age` (8.9%) and `is_new_merchant` (7.1%), matching the exploratory plots; importance does not show causation.

## Conclusions and future work

CatBoost is a better fraud ranker than Logistic Regression, but the gain is small, which suggests most of the usable signal is already in simple relationships, or that the synthetic data is only partly separable. Even the better model misses about 60% of fraud at a sensible precision, and its strong ROC-AUC would hide that if it were the only number reported. Limitations: synthetic data, one split with no cross-validation, untuned hyperparameters, only three thresholds, exploratory analysis done on all labeled rows before the split (the local test set was never used for fitting or tuning), and an unverified leakage feature.

What I would try next: tune CatBoost (depth, learning rate, regularization, more trees) and compare LightGBM or XGBoost; use cross-validation and hold out the test set before any exploration; choose the threshold from the cost of a missed fraud versus a false alarm instead of maximizing F1; engineer interaction features among velocity, merchant risk and authentication; test the models with and without `is_ai_generated_scam_attempt` once its origin is clear.

## How to reproduce your results

1. **Get the data.** Accept the competition rules on the [Kaggle page](https://www.kaggle.com/competitions/playground-series-s6e11) and download `train.csv`, `test.csv` and `sample_submission.csv` into `data/` (instructions and Kaggle CLI command in [`data/README.md`](data/README.md)). No data is committed to this repository.
2. **Install packages** (Python 3.13 was used; versions in `requirements.txt`):

```bash
git clone https://github.com/Prabin321/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

3. **Run `credit_fraud_detection.ipynb`** top to bottom (Restart & Run All, a few minutes). It produces every number above and writes all figures to `figures/`.
4. **Run `submission.ipynb`** (optional) top to bottom. It retrains CatBoost on all of `train.csv` and writes `submission.csv`, ready to upload to Kaggle.

## Overview of files

| File | What it does |
|---|---|
| `credit_fraud_detection.ipynb` | The whole analysis: loading, data checks, feature table, exploratory plots, split, Logistic Regression baseline, CatBoost, threshold choice, local-test evaluation, conclusions |
| `submission.ipynb` | Retrains the final CatBoost on all of `train.csv`, predicts `test.csv`, writes `submission.csv` |
| `utils.py` | Settings shared by the notebooks: column lists, excluded feature, CatBoost parameters, feature preparation |
| `figures/` | Plots saved by the notebook (the README uses `eda_key_feature_distributions.png` and `model_comparison_*_curve.png`; the rest are the notebook's other outputs) |
| `data/README.md` | Where to download the data and what the columns are (the data itself is git-ignored) |
| `images/project-logo.png` | Logo at the top of this README |
| `requirements.txt` | Python packages |

## Citations

* Kaggle. *Playground Series, Season 6, Episode 11.* https://www.kaggle.com/competitions/playground-series-s6e11
* Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS 31.
* Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research 12, 2825-2830.

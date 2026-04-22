# Multivariate Credit-Amount Regression

A linear-regression model that estimates the size of a loan (`AMT_CREDIT`) approved to a borrower, given a small set of observable characteristics from the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset.

## What this project is

An **affordability regression** — it predicts the loan principal that is internally consistent with a borrower's profile and their proposed annuity payment. The five features used are income, annuity, an external credit-score proxy (`EXT_SOURCE_3`), employment duration, and household size. Target is `AMT_CREDIT`, log-transformed.

## What this project is *not*

A credit-risk classifier. The binary default indicator `TARGET` is deliberately set aside here. A proper default-risk model is a classification problem calling for Weight-of-Evidence feature engineering, logistic regression / gradient boosting, and evaluation via AUC, KS, and Gini. That is the natural follow-up; see the roadmap at the bottom of `main.ipynb`.

## Headline results

On 40,446 held-out applications (20% of 202,229 cleaned rows):

| Model | Test R² (log scale) |
| --- | --- |
| Baseline — `log_income` alone | 0.16 |
| Multivariate (five features) | **0.71** |

The notebook includes a feature-contribution decomposition showing that most of the multivariate lift comes from `AMT_ANNUITY`, which is mechanically related to `AMT_CREDIT` through the amortisation formula `annuity = credit · r / (1 − (1+r)^−n)`. The remaining features each add less than one percentage point of R². That honest accounting is in §11 of the notebook.

## Running it

The Kaggle CSVs are not committed to this repo (they are ~2.6 GB and freely available). To reproduce:

1. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and place `application_train.csv` next to `main.ipynb`.
2. Install dependencies:

   ```bash
   pip install numpy pandas scikit-learn scipy matplotlib jupyter
   ```

3. Open and run `main.ipynb` top to bottom.

## Methods used

- **Sentinel handling** — `DAYS_EMPLOYED = 365243` encodes "not currently employed" (self-employed, retired, unemployed) in 18% of rows. Replaced with `NaN` and preserved as an indicator column `DAYS_EMPLOYED_ANOM` so the missingness remains available to the model.
- **Outlier capping** — 99th-percentile winsorisation applied to the three monetary columns only; flag and bounded columns left alone.
- **Log transformations** — `log1p` on the three right-skewed monetary variables, which makes OLS residuals approximately homoscedastic and lets the coefficients be read as elasticities.
- **Diagnostics** — residuals-vs-fitted plot and Q-Q plot of residuals against the standard normal, to check the Gauss-Markov / normality assumptions.

## Roadmap

The notebook closes with a roadmap for the default-risk follow-up: switching target to `TARGET`, WoE / Information Value feature engineering, L2-regularised logistic regression as the classical scorecard baseline, LightGBM as the benchmark, evaluation via AUC / KS / Gini with a calibration curve and Population Stability Index for stability checks, and aggregating the supplementary Home Credit tables (`bureau`, `previous_application`, `credit_card_balance`, `installments_payments`) per `SK_ID_CURR` for a meaningful feature expansion.

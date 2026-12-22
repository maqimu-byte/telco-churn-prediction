# Telco Customer Churn Prediction

Predicting which customers will leave a telecom provider, so a retention team can rank customers for outreach. The task is close to **policy-lapse prediction in insurance**: a moderately imbalanced binary outcome (26.5% churners), driven by tenure, contract type, payment method and product holdings.

**Dataset:** IBM Telco Customer Churn sample (7,043 customers, 21 columns).

## Results (held-out test set)

| Metric | Final model (L1 logistic regression) |
|---|---|
| ROC-AUC | **0.843** (95% CI 0.820–0.863) |
| PR-AUC | **0.636** (95% CI 0.582–0.686) vs. 0.265 no-skill |
| Recall at chosen threshold (0.33) | 0.725 (catches 271 of 374 churners) |
| Train / CV / test ROC-AUC | 0.849 / 0.846 / 0.843, so it generalizes well |

The tuned random forest (0.846) and histogram gradient boosting (0.851) reached the same level, so the simpler, interpretable model was kept.

## What this project shows

| Notebook | Contents |
|---|---|
| [`01_eda_and_preprocessing.ipynb`](notebooks/01_eda_and_preprocessing.ipynb) | Data audit (hidden missing values in `TotalCharges`, type fixes), variable grouping, churn rates by segment, statistical tests |
| [`02_modeling_and_evaluation.ipynb`](notebooks/02_modeling_and_evaluation.ipynb) | Experimental design, augmentation study, tuning, threshold selection, bias–variance diagnosis, error analysis, robustness |

- **Imbalance handled with evidence, not by default:** class weights and SMOTE-NC were compared with no augmentation. Neither improved ranking quality (PR-AUC change ≤ 0.02); they only moved the operating point. An audit of the synthetic rows checked distribution shift and class overlap.
- **A leakage demonstration:** oversampling *before* cross-validation inflates CV PR-AUC from 0.657 to 0.849, which shows why resampling must happen inside the folds.
- **Model selection:** logistic regression (L1/L2), random forest and gradient boosting, each with stated assumptions and likely failure modes. Tuning cut the random forest's train–CV gap from 0.38 to 0.066.
- **Decision-oriented evaluation:** the threshold is chosen on out-of-fold predictions only. Results include bootstrap confidence intervals, repeated CV, learning curves, and a profile of the churners the model misses.

## Tech

Python · pandas · NumPy · scikit-learn · SciPy · matplotlib · Jupyter

## Run it

```bash
pip install -r requirements.txt
# download the dataset into data/ (see data/README.md)
jupyter notebook
```

## Team

Group project for MAI103 Data Science, Master of AI, Seneca Polytechnic (Fall 2026), by **Qianmeng (Laura) Ma**, **Tashrif Gani** and **David**.

**My contributions**
- **Modelling and evaluation (`02_modeling_and_evaluation.ipynb`):** I wrote this notebook in full: experimental design, the augmentation study, model tuning and the whole evaluation (threshold selection, train/CV/test comparison, bias–variance diagnosis, error analysis, robustness checks).
- **EDA and preprocessing (`01_eda_and_preprocessing.ipynb`):** a team effort.

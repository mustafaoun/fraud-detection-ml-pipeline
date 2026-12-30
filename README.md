# Fraud Detection ML Pipeline

An experimental machine-learning workflow for payment-fraud detection using XGBoost, PCA/GMM anomaly features, and SHAP. Deployment is not complete.

> This portfolio project focuses on careful evaluation, feature engineering, model explainability, and documenting limitations.

## Evaluation metrics

| Decision | Result |
|---|---|
| Primary model | XGBoost with PCA + GMM anomaly features |
| Fraud recall | **91.17%** on the held-out test set |
| Fraud precision | **11.09%** on the held-out test set |
| Ranking quality | **0.9326 AUC-ROC** |
| Operating threshold | **0.0536**, selected on validation data |

These metrics are saved in `notebooks/04_xgboost_svm.ipynb`. The threshold was selected on validation data; the held-out test data was used for final evaluation.

## The business problem

Fraud is rare, costly, and constantly changing. A model that looks accurate can still miss most fraud, while a model optimized only for precision may let too much fraud through. This project treats fraud detection as an operational decision problem:

- Explore a recall-oriented operating point on imbalanced traffic.
- Select the alert threshold without looking at test labels.
- Surface why individual alerts were made.
- Plan for drift, delayed chargeback labels, privacy, and real investigator capacity.

## Evaluation method and evidence

The saved output in `notebooks/04_xgboost_svm.ipynb` supports the metrics above. The threshold was selected on validation data; the held-out test set was used for final evaluation. This is an offline experiment, not evidence of production performance.

## Deployment status

**In progress.** The repository contains modeling notebooks and supporting documentation, but no deployed scoring API or production deployment. Packaging and serving the model remain future work.

## Architecture

```text
Raw transaction + identity data
        |
        v
EDA: class imbalance, missingness, amount, time, and feature redundancy
        |
        v
Train / validation / test split
        |
        +---- Cleanlab audit + SMOTE on training data only
        |     Validation and test retain real fraud prevalence
        v
Feature engineering
  median/mode imputation -> V-feature scaling -> PCA -> GMM
        |
        +---- PCA features + GMM anomaly features
        v
Modeling
  XGBoost tuning on training-only sample -> final fit -> threshold selection on validation
        |
        +---- final one-time evaluation on untouched test set
        v
SHAP explanations + drift monitoring + privacy-aware deployment design
```

## What I built

### 1. Leakage-resistant training and evaluation

- Created stratified **train / validation / test** splits before any oversampling.
- Applied **SMOTE only to training data**; validation and test preserve realistic fraud prevalence.
- Used Cleanlab as a label-quality diagnostic rather than automatically deleting potentially valuable fraud examples.
- Tuned XGBoost on training-only data and selected the decision threshold on validation data. The test labels were used once for the final result.

### 2. Feature engineering that captures unusual behavior

- Reduced the high-dimensional `V` feature block with PCA.
- Fit a Gaussian Mixture Model on the PCA space and added `gmm_anomaly_score` plus cluster membership as model features.
- Centralized preprocessing artifacts so the same fitted imputer, scaler, PCA, and GMM are reused consistently at inference.

### 3. Model selection for a real operating objective

- Tuned XGBoost on training-only data, then retrained the selected configuration on the resampled training data.
- Compared XGBoost with a LinearSVC baseline trained on the PCA features.
- Chose the operating threshold using validation data rather than assuming the default probability cutoff is appropriate for fraud operations.

### 4. Explainable alerts with SHAP

Global SHAP identifies the features that most influenced the saved XGBoost model, including `TransactionAmt`, PCA features, and `gmm_anomaly_score`. Local waterfall plots make individual alert decisions auditable.

| Global top-20 SHAP drivers | High-confidence fraud | Borderline case | False positive |
|---|---|---|---|
| ![Global SHAP](reports/artifacts/shap/global_shap_summary_top20.png) | ![High-confidence fraud](reports/artifacts/shap/high_confidence_fraud_waterfall.png) | ![Borderline case](reports/artifacts/shap/borderline_case_waterfall.png) | ![False positive](reports/artifacts/shap/false_positive_waterfall.png) |

**High-confidence fraud.** `C1`, `D8`, `C14`, and `C13` jointly pushed the prediction toward fraud, with no material opposing signals among the largest SHAP contributions.

**Borderline case.** `C1` increased fraud risk while `C13`, `day_of_week`, and `C14` pushed in the legitimate direction. The mixed signal illustrates a case that may benefit from analyst review.

**False positive.** A legitimate transaction was flagged for review at the selected threshold. Its leading features reduced the fraud score, but not enough to fall below the threshold.

SHAP explains the model's use of input patterns; it does not claim that a feature caused fraud.

## Monitoring design

The proposed drift-monitoring approach is documented in `reports/drift_monitoring_design.md`; it is not implemented or running.

## Limits

- The reported metrics come from a saved held-out split; a time-based evaluation and future performance are not established.
- The recall-oriented operating point has low precision, so many flagged transactions may be legitimate. Operational suitability and review costs were not measured.
- The project has no deployed scoring API, production monitoring, or verified business impact.
- Raw data and model artifacts are excluded; results depend on obtaining the source data under its terms and regenerating the notebook outputs.

## Tech stack

`Python` · `Pandas` · `DuckDB` · `scikit-learn` · `XGBoost` · `Cleanlab` · `imbalanced-learn` · `Optuna` · `SHAP` · `Matplotlib` · `Seaborn` · `Jupyter`

## Data and reproducibility

This project uses the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/c/ieee-fraud-detection/data). Raw CSV files, the local DuckDB database, processed parquet files, and model binaries are intentionally excluded from GitHub: they are large, source-governed, or regenerated by the pipeline. See [data/README.md](data/README.md) for setup and [models/README.md](models/README.md) for regenerated model artifacts.

The repository includes executed notebooks, saved metrics, SHAP plots, requirements, and a monitoring design. Raw data and regenerated model artifacts are not included.

## Repository structure

```text
notebooks/
  01_eda.ipynb                  # data quality and fraud-pattern exploration
  02_cleanlab_smote.ipynb       # split design, label audit, training-only SMOTE
  03_pca_gmm.ipynb              # PCA + GMM feature engineering
  04_xgboost_svm.ipynb          # tuning, comparison, calibration, final evaluation
  05_shap_explainability.ipynb  # global/local explanations and business metrics
models/                          # persisted model and preprocessing artifacts
reports/artifacts/shap/          # saved SHAP plots and values
reports/drift_monitoring_design.md
data/README.md                   # data acquisition and local setup
models/README.md                 # regenerated model-artifact notes
```

## Reproduce

Download `train_transaction.csv` and `train_identity.csv` from the competition and place them in `data/`, following [`data/README.md`](data/README.md). The raw files are not included in this repository.

The commands below are documented setup instructions and notebook steps; they were not run during this README update.

```bash
pip install -r requirements.txt
```

Run the notebooks in order:

1. `01_eda.ipynb`
2. `02_cleanlab_smote.ipynb`
3. `03_pca_gmm.ipynb`
4. `04_xgboost_svm.ipynb`
5. `05_shap_explainability.ipynb`

Notebooks 02-05 depend on persisted outputs from the preceding stage. The SHAP notebook is read-only with respect to model training: it loads the saved XGBoost model and locked validation-selected threshold.

## Next steps

1. Package the preprocessing pipeline, model, and locked threshold behind a versioned FastAPI scoring service with schema validation and audit logging.
2. Evaluate with a time-based split and compare SMOTE against class-weighted XGBoost with probability calibration.
3. Connect analyst outcomes and chargebacks to the monitoring workflow, then set a review threshold with fraud-operations capacity and loss costs.
4. Prototype secure-aggregation federated learning with differential privacy before cross-bank model collaboration.

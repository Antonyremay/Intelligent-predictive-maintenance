# Intelligent Predictive Maintenance System

An end-to-end Machine Learning project focused on predicting turbofan engine failure risk and estimating Remaining Useful Life (RUL) using NASA's C-MAPSS dataset.

## Project Overview

Unexpected engine failures can lead to equipment downtime, increased maintenance costs, and operational risks. Predictive maintenance uses historical sensor measurements and machine learning techniques to identify potential failures before they occur.

This project aims to develop a predictive maintenance system that analyses turbofan engine sensor data to estimate engine health, identify engines approaching failure, and predict their remaining useful life.

## Project Objectives

The project focuses on two primary machine learning tasks:

1. **Engine Failure Risk Classification:** Classify whether an engine is approaching failure based on its estimated Remaining Useful Life (RUL). The high-risk threshold is RUL ≤ 30 cycles.
2. **Remaining Useful Life Prediction:** Predict the number of operational cycles remaining before an engine reaches its simulated failure point.

## Dataset

- **Dataset:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)
- **Subset:** FD001
- **Training engines:** 100
- **Test engines:** 100
- **Sensor measurements:** 21
- **Operating settings:** 3
- **Operating conditions:** 1
- **Fault mode:** HPC degradation

### Dataset Files

| File | Description |
|---|---|
| `train_FD001.txt` | Training engine operating and sensor data |
| `test_FD001.txt` | Test engine data with incomplete operating trajectories |
| `RUL_FD001.txt` | Actual remaining useful life at the final recorded cycle of each test engine |

The raw dataset is maintained locally and excluded from Git tracking.

## Technology Stack

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Development Environment:** Jupyter Notebook, VS Code, Anaconda
- **Version Control:** Git and GitHub

## Project Workflow

The project is organized into ten phases:

1. Project Setup and Data Understanding
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Data Preparation and Validation
5. Classification Models
6. Regression Models
7. Model Improvement and Hyperparameter Tuning
8. Model Explainability
9. Model Persistence and Deployment
10. Portfolio Documentation and GitHub

## Project Progress

### Phase 1 – Project Setup and Data Understanding

- Loaded the FD001 training and test datasets.
- Assigned descriptive names to all 26 columns.
- Inspected dataset structure and dimensions.
- Identified unique engine IDs.
- Inspected operating cycles for individual engines.
- Loaded the test RUL file.
- Verified that the number of test engines matches the number of RUL records.
- Configured the local Git repository and connected it to GitHub.

### Phase 2 – Exploratory Data Analysis (EDA)

- Identified constant sensors and examined sensor variability.
- Analysed sensor distributions using descriptive statistics and visualizations.
- Examined correlations between sensor measurements.
- Visualised sensor behaviour across selected engines.
- Investigated relationships between sensor readings and Remaining Useful Life (RUL).
- Analysed sensor distributions across different failure stages.
- Identified a preliminary set of potentially useful sensors.

### Phase 3 – Feature Engineering

- Calculated RUL for every training observation using engine-specific maximum operating cycles.
- Verified RUL calculations for selected engines.
- Created a binary failure-risk target using an RUL threshold of 30 cycles.
- Created failure-stage categories based on RUL.
- Analysed the failure-risk class distribution.
- Generated rolling mean features using a window size of 5.
- Generated rolling standard deviation features using a window size of 5.
- Created sensor trend features using first-order differences.
- Prepared a preliminary set of 51 candidate features for model development.

### Phase 4 – Data Preparation and Validation

- Split the training dataset into training and validation sets using `GroupShuffleSplit`.
- Grouped the split by engine ID to prevent engines from appearing in both sets.
- Prepared separate features and target variables for classification and regression.
- Examined the target distributions in both datasets.
- Created preprocessing pipelines using `SimpleImputer` and `StandardScaler`.
- Applied scaling to the classification and regression data where appropriate.
- Prepared imputed, unscaled features for tree-based models.
- Verified feature consistency and checked for missing values after preprocessing.

**Dataset split:**
- Training: 80 engines, 16,561 observations.
- Validation: 20 engines, 4,070 observations.

### Phase 5 – Classification Models

**Objective:** Identify engines approaching failure using a binary failure-risk classification target.

Trained and evaluated:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

#### Baseline Model Evaluation

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 97% | 94% | 97% |
| Failure Precision | 89% | 81% | 93% |
| Failure Recall | 88% | 82% | 86% |
| Failure F1-score | 88% | 82% | 89% |
| ROC-AUC | 0.9921 | 0.8937 | 0.9911 |

#### Class Imbalance Investigation

- Identified an approximately 85:15 distribution between non-failure and failure-risk observations.
- Examined false negatives from the baseline Random Forest.
- Analysed false-negative RUL values and predicted failure probabilities.
- Tested `class_weight='balanced'` with Random Forest.
- Compared baseline and balanced Random Forest performance.

#### Classification Threshold Experiments

Tested different prediction thresholds using Random Forest predicted probabilities.

| Model | Threshold | Precision | Recall | F1-score | False Positives | False Negatives |
|---|---:|---:|---:|---:|---:|---:|
| Baseline RF | 0.50 | 92.89% | 86.45% | 89.56% | 41 | 84 |
| Baseline RF | 0.40 | 85.54% | 91.61% | 88.47% | 96 | 52 |
| Baseline RF | 0.30 | 78.16% | 94.68% | 85.63% | 164 | 33 |
| Balanced RF | 0.50 | 91.88% | 85.81% | 88.74% | 47 | 88 |
| Balanced RF | 0.40 | 85.25% | 89.52% | 87.33% | 96 | 65 |
| Balanced RF | 0.30 | 79.56% | 93.55% | 85.99% | 149 | 40 |

**Classification findings:**

- Logistic Regression achieved the highest baseline ROC-AUC.
- Random Forest achieved the highest baseline precision and F1-score.
- Decision Tree performed less effectively than the other baseline models.
- Class weighting did not improve overall validation performance.
- Lowering the classification threshold increased failure recall while also increasing false alarms.
- A threshold of 0.40 is a promising candidate for further investigation, but the final threshold has not yet been selected.

### Phase 6 – Regression Models

**Objective:** Estimate the Remaining Useful Life of turbofan engines.

Trained and evaluated:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

#### Baseline Regression Model Evaluation

| Metric | Linear Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| MAE | 29.69 | 36.54 | **24.40** |
| RMSE | 37.72 | 52.15 | **33.69** |
| R² | 0.6699 | 0.3691 | **0.7366** |

**Regression findings:**

- Random Forest Regressor achieved the best baseline performance.
- Linear Regression provided a reasonable baseline.
- Decision Tree Regressor showed comparatively higher prediction errors.

### Phase 7 – Model Improvement and Hyperparameter Tuning

**Objective:** Improve model performance through hyperparameter tuning, feature importance analysis, overfitting investigation and feature selection.

#### Hyperparameter Tuning

Applied `RandomizedSearchCV` with group-based cross-validation to account for multiple observations belonging to the same engine.

**Random Forest Classifier – Best Parameters:**

```python
{
    'class_weight': None,
    'max_depth': 40,
    'max_features': 'log2',
    'min_samples_leaf': 3,
    'min_samples_split': 4,
    'n_estimators': 180
}
```

Best cross-validation F1-score: **0.8576**

**Tuned Classifier Validation Results:**

| Metric | Result |
|---|---:|
| Accuracy | 97% |
| Failure Precision | 92% |
| Failure Recall | 86% |
| Failure F1-score | 0.89 |
| ROC-AUC | 0.9921 |

**Random Forest Regressor – Best Parameters:**

```python
{
    'max_depth': 20,
    'max_features': 'sqrt',
    'min_samples_leaf': 4,
    'min_samples_split': 8,
    'n_estimators': 300
}
```

Best cross-validation MAE: **30.0704 cycles**

**Tuned Regressor Validation Results:**

| Metric | Baseline RF | Tuned RF |
|---|---:|---:|
| MAE | 24.4039 | **24.0082** |
| RMSE | 33.6916 | **33.0894** |
| R² | 0.7366 | **0.7460** |

The tuned regressor achieved modest improvements across all three validation metrics.

#### Overfitting Analysis

Compared training and validation performance to investigate model generalization.

| Model | Training Metric | Validation Metric |
|---|---:|---:|
| Baseline RF Regressor | MAE: 9.79 | MAE: 24.40 |
| Tuned RF Regressor | MAE: 16.56 | MAE: 24.01 |
| Tuned RF Classifier | F1: 0.9804 | F1: 0.8898 |

The tuned regressor showed a smaller training-validation gap than the baseline, suggesting improved generalization. The tuned classifier showed a noticeable gap, indicating some overfitting.

#### Feature Importance and Selection

- Examined Random Forest feature importance for classification and regression.
- Identified common important features across both tasks.
- Selected 12 common features from the original 51 candidate features.
- Compared reduced-feature models against the full-feature models.

**Feature Selection Results – Regression:**

| Metric | 51 Features | 12 Features |
|---|---:|---:|
| MAE | **24.0082** | 24.3804 |
| RMSE | **33.0894** | 33.7173 |
| R² | **0.7460** | 0.7362 |

**Feature Selection Results – Classification:**

| Metric | 51 Features | 12 Features |
|---|---:|---:|
| Accuracy | 97% | 97% |
| Failure Precision | 92% | 92% |
| Failure Recall | 86% | 87% |
| Failure F1-score | 0.89 | 0.89 |
| ROC-AUC | 0.9921 | 0.9919 |

**Feature selection findings:**

- The 12-feature classification model maintained performance close to the 51-feature model.
- The 12-feature regression model showed a small decrease in predictive performance.
- The full 51-feature set remains the preferred choice for regression.
- The reduced 12-feature set is a promising alternative for classification.

## Current Model Selection

| Task | Selected Model | Validation Performance |
|---|---|---|
| Failure Risk Classification | Tuned Random Forest Classifier | F1: 0.89, ROC-AUC: 0.9921 |
| Remaining Useful Life Prediction | Tuned Random Forest Regressor | MAE: 24.01, RMSE: 33.09, R²: 0.7460 |

These are validation results. Final model performance will be assessed using the official NASA test dataset.


## Project Status

**Completed: Phases 1–7**

The project has completed data understanding, exploratory data analysis, feature engineering, data preparation, classification, regression, hyperparameter tuning, overfitting investigation and feature selection.

The next stage focuses on model explainability, followed by final testing, persistence and deployment.

## License

This project is licensed under the MIT License.
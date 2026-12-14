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

**Note:** Feature selection is preliminary and will be further evaluated during model development.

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

Trained and evaluated the following classification models:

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
- Class weighting did not improve the Balanced Random Forest's overall validation performance.
- Lowering the classification threshold increased failure recall while also increasing false alarms.
- The baseline Random Forest at a threshold of 0.40 is a promising candidate for further investigation, but the final threshold has not yet been selected.

## Planned Machine Learning Models

### Classification

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Regression

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Model Improvement and Explainability

- RandomizedSearchCV
- Feature selection
- Model comparison and evaluation
- SHAP explanations

## Planned Deployment

- Model persistence using Joblib
- Reusable prediction functions
- Streamlit application
- Engine health and Remaining Useful Life dashboard

## Repository Structure

```text
Intelligent-Predictive-Maintenance/
│
├── CMAPSSData/          # Local dataset (excluded from Git)
├── notes/
│   └── 01_Data_Understanding.ipynb
├── models/              # Saved models
├── results/             # Evaluation results
├── src/                 # Reusable Python modules
├── README.md
├── requirement.txt
├── .gitignore
└── LICENSE
```

## Project Status

**Current Progress: Phases 1–5 Completed**

The project has completed data understanding, exploratory data analysis, preliminary feature engineering, data preparation and validation, and initial classification model development.

Three classification algorithms have been evaluated, along with class imbalance handling and prediction threshold experiments.


## License

This project is licensed under the MIT License.
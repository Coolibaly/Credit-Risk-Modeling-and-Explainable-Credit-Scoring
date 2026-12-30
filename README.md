# Credit Risk Modeling and Explainable Credit Scoring

## Overview

This project focuses on credit risk modeling, machine learning-based default prediction, model evaluation, explainability, and credit scorecard development.

It aims to build an analytical framework for estimating the probability of credit default and interpreting the factors influencing credit risk predictions.

The project combines statistical analysis, supervised machine learning, explainable AI, and traditional credit scoring methodologies.

## Objectives

- Understand and analyze credit-related datasets.
- Perform exploratory data analysis.
- Engineer predictive features.
- Prepare data for machine learning.
- Develop credit default prediction models.
- Evaluate model discrimination and predictive performance.
- Interpret individual predictions.
- Calculate Weight of Evidence (WoE) and Information Value (IV).
- Develop credit scorecard-related calculations.
- Implement Population Stability Index (PSI) calculations for distribution monitoring.

## Project Structure

```text
credit-risk-modeling-explainable-scoring/
│
├── notebooks/
│   ├── 01-EDA.ipynb
│   ├── 02-Feature-enginnering.ipynb
│   ├── 03-Preparation.ipynb
│   ├── 04-ml_modelling.ipynb
│   ├── 05-interpretability.ipynb
│   └── 06-scorecard.ipynb
│
├── src/
│   ├── interpretability_utils.py
│   ├── ml_evaluation.py
│   ├── scorecard_utils.py
│   └── utils.py
│
├── models/
├── artifacts/
├── README.md
└── .gitignore
```

## Methodology

### 1. Exploratory Data Analysis

Analysis of the credit dataset, including:

- Data structure and quality.
- Missing values.
- Variable distributions.
- Target variable distribution.
- Relationships between explanatory variables and default behavior.

### 2. Feature Engineering

Development and transformation of predictive variables to improve the representation of borrower credit risk.

### 3. Data Preparation

Preparation of datasets for supervised learning, including:

- Missing-value imputation.
- Feature scaling.
- Training and testing datasets.
- Class imbalance considerations.

### 4. Machine Learning Modeling

The implementation includes the following algorithms:

- Logistic Regression.
- Random Forest.
- Gradient Boosting.

### 5. Model Evaluation

The project implements several credit risk evaluation metrics:

| Metric | Purpose |
|---|---|
| ROC-AUC | Measures discrimination ability |
| Gini Coefficient | Derived from ROC-AUC |
| KS Statistic | Measures separation between default and non-default populations |
| F1-Score | Balances precision and recall |
| Precision | Measures the reliability of positive predictions |
| Recall | Measures the proportion of detected defaults |
| Brier Score | Evaluates probability prediction quality |
| Log Loss | Evaluates probabilistic prediction quality |
| Confusion Matrix | Summarizes classification outcomes |

The project also includes stratified cross-validation using five folds.

### 6. Explainable Credit Risk Modeling

The interpretability module includes a local explanation approach for Logistic Regression.

It calculates individual feature contributions using:

Contribution = Coefficient × Standardized Feature Value

It also reconstructs the logistic regression log-odds and corresponding predicted probability.

The implementation includes a function for generating an explanatory credit decision letter based on positive and negative feature contributions.

### 7. Credit Scorecard Analytics

The scorecard module includes:

**Weight of Evidence (WoE)**

Used to evaluate the relationship between feature bins and the default target.

**Information Value (IV)**

Used to assess the predictive information contained in a feature.

**Score Contribution**

A function for translating feature values and model coefficients into score contributions.

**Population Stability Index (PSI)**

Used to compare expected and actual distributions for population stability monitoring.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Jupyter Notebook
- Pickle

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-modeling-explainable-scoring.git

cd credit-risk-modeling-explainable-scoring

python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

## Execution Workflow

Execute the notebooks in the following order:

1. Exploratory Data Analysis.
2. Feature Engineering.
3. Data Preparation.
4. Machine Learning Modeling.
5. Model Interpretability.
6. Credit Scorecard Development.

## Model Governance and Limitations

This project is an educational and analytical implementation of credit risk modeling techniques.

Before any production or real-world lending deployment, additional work is necessary:

- Out-of-time validation.
- Probability of Default (PD) calibration.
- Threshold optimization.
- Fairness and bias assessment.
- Data leakage prevention.
- Model stability monitoring.
- Independent model validation.
- Regulatory and legal review.

The generated decision explanations should not be considered proof of regulatory compliance.

## Future Improvements

- Implement SHAP-based model explanations.
- Add Probability of Default calibration.
- Introduce reject inference methodologies.
- Add credit risk segmentation.
- Implement model drift monitoring.
- Develop a complete scorecard with points-to-double-odds scaling.
- Add automated model validation reports.
- Build an API for credit risk predictions.
- Introduce model versioning and experiment tracking with MLflow.

## Author

**Abdoul-Latif Coulibaly**

Areas of interest:

- Credit Risk Modeling
- Financial Machine Learning
- Explainable Artificial Intelligence
- Credit Scoring
- Quantitative Risk Analytics

## License

Specify the appropriate license before public distribution.
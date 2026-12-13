# Predictive Modeling and Risk Scoring for Bank Customer Churn

## Executive summary
The supplied dataset contains **10,000 records** and 14 columns. The target `Exited` has 2,037 churn cases and 7,963 retained cases (observed churn rate **20.37%**). Five classifiers were evaluated on a stratified 80/20 holdout split. **Gradient Boosting** was selected by highest ROC-AUC, with F1 as tie-breaker.

## Data preparation
Missing cells: 0; duplicate rows: 0. Excluded from model inputs: CustomerId, Surname, Year. Numeric features are median-imputed and standardized; categorical features are mode-imputed and one-hot encoded. Engineered features include balance-to-salary ratio, product density, engagement-product interaction, and age-tenure interaction.

## Model evaluation
| Model               |   Accuracy |   Precision |   Recall |    F1 |   ROC_AUC |
|:--------------------|-----------:|------------:|---------:|------:|----------:|
| Gradient Boosting   |      0.871 |       0.791 |    0.494 | 0.608 |     0.867 |
| Random Forest       |      0.849 |       0.635 |    0.607 | 0.621 |     0.861 |
| Extra Trees         |      0.805 |       0.516 |    0.705 | 0.596 |     0.849 |
| Decision Tree       |      0.762 |       0.451 |    0.786 | 0.573 |     0.841 |
| Logistic Regression |      0.710 |       0.383 |    0.698 | 0.494 |     0.776 |

Selected model: **Gradient Boosting**. ROC-AUC: **0.867**; F1: **0.608**; accuracy: **0.871**; precision: **0.791**; recall: **0.494**.

## Explainability
Permutation importance on held-out test data:

| Feature            |   Importance_Mean |   Importance_Std |
|:-------------------|------------------:|-----------------:|
| Age                |            0.1284 |           0.0025 |
| NumOfProducts      |            0.1102 |           0.0062 |
| Geography          |            0.0166 |           0.0017 |
| Balance            |            0.0133 |           0.0026 |
| EngagementProduct  |            0.0108 |           0.0004 |
| IsActiveMember     |            0.0079 |           0.0001 |
| BalanceSalaryRatio |            0.0075 |           0.0021 |
| Gender             |            0.0069 |           0.0017 |
| CreditScore        |            0.0024 |           0.0010 |
| ProductDensity     |            0.0003 |           0.0007 |

Importance is model-specific and does not prove causation.

## Dashboard
The Streamlit app provides a customer risk calculator, adjustable review threshold, model comparison, ROC curve, permutation importance, dataset overview, and test-prediction download.

## Limitations and responsible use
A random holdout split does not establish future-period performance. Validate temporal performance, probability calibration, fairness, drift, privacy/security, and business impact before deployment. Do not use this prototype as the sole basis for adverse customer decisions.

# Executive Summary — Bank Customer Churn Risk

**Objective:** Estimate churn likelihood to help prioritize retention outreach.

**Dataset:** 10,000 records; churn cases 2,037; observed churn rate 20.37%; missing cells 0.

**Selected model:** Gradient Boosting

**Holdout performance:** ROC-AUC 0.867 | F1 0.608 | Accuracy 0.871 | Precision 0.791 | Recall 0.494.

**Included:** trained model, five-model comparison, Streamlit risk calculator, threshold control, feature importance, ROC curve, test predictions, and training script.

**Run:** `python -m pip install -r requirements.txt` then `streamlit run app.py`.

**Caution:** Scores are predictive estimates, not certainty or causal explanations. Validate calibration, fairness, time-based performance, and business impact before operational use.

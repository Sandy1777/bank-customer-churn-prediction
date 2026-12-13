# Bank Customer Churn Prediction & Risk Scoring

## Contents
- `dataset/European_Bank.csv`: source dataset.
- `artifacts/best_churn_model.joblib`: trained preprocessing and classifier pipeline.
- `artifacts/model_comparison.csv`: holdout metrics for five models.
- `artifacts/test_predictions.csv`: test probabilities and predictions.
- `artifacts/permutation_importance.csv`: held-out permutation importance.
- `app.py`: Streamlit customer risk dashboard.
- `src/train.py`: reproducible training script.
- `reports/`: report and executive summary (PDF and Markdown).
- `assets/`: charts.

## Method
10,000 rows; churn rate 20.37%; stratified 80/20 split (random_state=42). Compared Logistic Regression, Decision Tree, Random Forest, Extra Trees, and Gradient Boosting. Selected by ROC-AUC, F1 tie-break.

## Windows setup
1. Install Python 3.10+ and select **Add Python to PATH**.
2. Extract ZIP and open Command Prompt in project folder.
3. `py -m venv .venv`
4. `.venv\Scripts\activate`
5. `python -m pip install -r requirements.txt`
6. `streamlit run app.py`

The trained model is already included. Optional retraining: `python src/train.py`.

## Responsible use
Predictions are estimates, not certainty or causal explanations. Validate temporal performance, calibration, fairness, drift, privacy, and business impact before production use. Do not use as sole basis for adverse customer decisions.

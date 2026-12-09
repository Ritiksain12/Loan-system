# CreditWise: Loan Approval Prediction

Predicts whether a loan application will be approved from the applicant's financial profile, as decision support for human underwriters.

**Live demo:** _add your Streamlit Community Cloud link here_

## Project structure
```
credit_wise_complete.ipynb   # full analysis: cleaning, EDA, modelling, tuning, explainability, bias audit
loan_approval_data.csv       # dataset (1,000 applications, 18 features, target = Loan_Approved)
app/
  app.py                     # Streamlit app
  loan_model.joblib          # trained pipeline + decision threshold
  requirements.txt
```

## Approach
1. Dropped the 50 rows with a missing target (labels are not imputed) and the `Applicant_ID` identifier
2. Leakage-free scikit-learn `Pipeline`: median/mode imputation, scaling and one-hot encoding are fitted on training data only
3. Stratified train/test split; 5-fold stratified CV to compare Logistic Regression, KNN, Naive Bayes, Random Forest and XGBoost
4. Feature-engineering **ablation**: ratio features (loan-to-income, monthly payment, savings-to-loan, collateral-to-loan) were tested rather than assumed to help
5. `RandomizedSearchCV` on Random Forest and XGBoost; best model chosen by CV PR-AUC
6. One-time evaluation on the held-out test set; decision-threshold analysis from a lender's perspective (cost of false approvals)
7. Explainability with permutation importance and SHAP
8. **Fairness check:** `Gender` was removed after showing it added no performance; approval and error rates were then audited by gender

## Results
Cross-validated comparison (5-fold, default settings):

| Model | F1 | ROC-AUC |
|---|---|---|
| XGBoost | 0.937 | 0.988 |
| Random Forest | 0.897 | 0.981 |
| Logistic Regression | 0.760 | 0.922 |
| Naive Bayes | 0.753 | 0.937 |
| KNN | 0.696 | 0.870 |

Tuned XGBoost on the held-out test set (190 applications): ROC-AUC 0.985, PR-AUC 0.958, F1 0.928 (precision 0.89, recall 0.97).
`Credit_Score` and `DTI_Ratio` are by far the strongest drivers.

> Replace these numbers with the ones from your own run of the notebook.

## Run locally
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```
To retrain, install `seaborn` and `matplotlib` too, then run all cells of `credit_wise_complete.ipynb`. It regenerates `loan_model.joblib`; copy it into `app/`.

## Limitations
- The dataset looks clean and largely synthetic (two features explain most of the signal), so real-world performance would likely be lower, and the app's probabilities are often close to 0% or 100%.
- The test set is small (190 rows), so CV scores are more reliable than the single test numbers.
- Probabilities are not calibrated, and no cost-sensitive analysis was done with real default costs.
- `Age` and `Marital_Status` are still used as features. A real lending system would need legal and fairness review of these.
- Portfolio project, not a production credit-scoring tool.

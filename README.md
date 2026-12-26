# CreditWise: Loan Approval Prediction

Predicts whether a loan application will be approved from the applicant's financial profile, as decision support for human underwriters — not as a final decision.

## Data

- 1,000 loan applications; 50 rows with a missing target label were dropped (labels are not imputed), leaving 950 applications.
- 31% of the remaining applications were approved.
- The app scores 17 applicant features: applicant and co-applicant income, employment status and employer category, age, marital status, dependents, credit score, existing loans, debt-to-income ratio, savings, collateral value, loan amount, term and purpose, property area and education level.
- Target: `Loan_Approved`.

## Approach

1. Dropped the 50 rows with a missing target and the `Applicant_ID` identifier.
2. Leakage-free scikit-learn `Pipeline`: median/mode imputation, scaling and one-hot encoding are fitted on training data only.
3. Stratified train/test split; compared Logistic Regression, KNN, Naive Bayes, Random Forest and XGBoost with 5-fold stratified cross-validation.
4. Tested engineered ratio features (loan-to-income, monthly payment, savings-to-loan, collateral-to-loan) by ablation instead of assuming they help.
5. Tuned Random Forest and XGBoost with `RandomizedSearchCV`; the best model was chosen by cross-validated PR-AUC.
6. Evaluated once on the held-out test set, with decision-threshold analysis from a lender's perspective (a false approval costs more than a false rejection).
7. Explained predictions with permutation importance and SHAP; the Streamlit app shows the top SHAP drivers for each application scored.
8. Fairness check: `Gender` was removed after showing it added no predictive value, and approval and error rates were then audited by gender.

## Results

Cross-validated comparison (5-fold, default settings):

| Model | F1 | ROC-AUC |
|---|---|---|
| XGBoost | 0.937 | 0.988 |
| Random Forest | 0.897 | 0.981 |
| Logistic Regression | 0.760 | 0.922 |
| Naive Bayes | 0.753 | 0.937 |
| KNN | 0.696 | 0.870 |

Tuned XGBoost on the held-out test set (190 applications): **ROC-AUC 0.985, PR-AUC 0.958, F1 0.928** (precision 0.89, recall 0.97).

`Credit_Score` and `DTI_Ratio` are by far the strongest drivers.

## Tech stack

Python, scikit-learn, XGBoost, SHAP, Pandas, Streamlit, joblib

## Repository structure

```
app.py              # Streamlit app: approval probability + SHAP drivers
loan_model.joblib   # trained pipeline + decision threshold
requirements.txt    # dependencies
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and next steps

- The dataset looks clean and largely synthetic (two features explain most of the signal), so real-world performance would likely be lower, and the app's probabilities are often close to 0% or 100%.
- The test set is small (190 rows), so the cross-validated scores are more reliable than the single test numbers.
- Probabilities are not calibrated, and no cost-sensitive analysis was done with real default costs.
- `Age` and `Marital_Status` are still used as features. A real lending system would need legal and fairness review of these.
- Portfolio project, not a production credit-scoring tool.
- Next: deploy the Streamlit app publicly, and add the training notebook and dataset (or a link to its source) to this repository so every result above is reproducible from the repo.

## Author

Ritik Sain — [LinkedIn](https://www.linkedin.com/in/ritikrj23) · [GitHub](https://github.com/Ritiksain12)

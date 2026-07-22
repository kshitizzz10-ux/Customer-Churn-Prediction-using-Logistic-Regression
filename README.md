# Customer Churn Prediction — Logistic Regression
Name : Kshitiz Goyal
Reg No. : 23BAI10318

## Objective
A telecommunications company wants to predict whether a customer is likely to churn (leave) based on demographic information and service usage. This project builds a Logistic Regression model to predict customer `Churn`.

## Dataset
Telco Customer Churn Dataset (Kaggle):
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

> Note: The dataset is **not** included in this repository. Download it from the Kaggle link above (file is typically named `WA_Fn-UseC_-Telco-Customer-Churn.csv`) and place it in the project root before running the notebook.

## Libraries Used
- pandas
- numpy
- matplotlib
- scikit-learn (`sklearn`)

## Methodology
1. **Data Understanding** — Loaded the dataset, inspected the first five records, and identified numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`), categorical features (gender, contract type, service usage fields, etc.), and the target variable (`Churn`).
2. **Data Preprocessing** — Dropped the non-predictive `customerID` column, converted `TotalCharges` to numeric, handled a small number of missing values, encoded categorical variables (label encoding for target, one-hot encoding for features), and split the data into 80% training / 20% testing sets.
3. **Model Development** — Scaled features with `StandardScaler` and trained a Logistic Regression model (`scikit-learn`) on the training set, generating predictions on the test set.
4. **Model Evaluation** — Evaluated the model using Accuracy, Precision, Recall, and F1-Score, and generated a Confusion Matrix.
5. **Conclusion** — Summarized key findings, the main drivers of customer churn, and a limitation of logistic regression for this problem.

## Results
| Metric | Value |
|--------|-------|
| Accuracy | 0.8070 |
| Precision | 0.6584 |
| Recall | 0.5668 |
| F1-Score | 0.6092 |

**Key finding:** The model correctly classifies about 81% of customers overall, but is noticeably less reliable when specifically identifying customers who will churn (recall of 0.5668), meaning it misses a meaningful share of actual churners. Contract type, tenure, and monthly charges are typically the strongest drivers of churn in this dataset.

## Conclusion
This project used Logistic Regression to predict customer churn for a telecom company based on demographic information and service usage. After preprocessing the data (encoding categorical variables, handling missing values, and scaling features), the model achieved an accuracy of 0.8070, precision of 0.6584, recall of 0.5668, and an F1-score of 0.6092 on the test set. This indicates the model is reasonably good at overall classification but has more difficulty specifically catching customers who are likely to churn, missing a meaningful fraction of them (as reflected in the lower recall).

Key factors typically influencing churn in this dataset include contract type (month-to-month customers churn more), tenure (newer customers churn more), and monthly charges. A key limitation of Logistic Regression here is that it assumes a linear relationship between the features (in log-odds space) and the outcome, so it may struggle to capture complex interactions — for example, how contract type and tenure jointly affect churn risk — that a non-linear model like a decision tree or gradient boosting could capture more effectively.

## How to Run
```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Assignment-2.ipynb
```

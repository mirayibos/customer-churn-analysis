# Customer Churn Analysis & Prediction

This project analyzes telecom customer churn data and builds machine learning models to identify customers at risk of leaving. The goal is to uncover key churn drivers and evaluate classification models on an imbalanced dataset (~73.5% retained, ~26.5% churned).

## Project Structure
- `customer_churn_eda.ipynb`: End-to-end Jupyter Notebook covering data cleaning, exploratory data analysis (EDA), preprocessing, modeling, and evaluation.
- `churn_eda_summary.png`: Visual summary of churn distribution by contract type and monthly charges.
- `model_evaluation.png`: ROC curve comparison and top 10 feature coefficients from the Logistic Regression model.

## Key Insights from EDA
- **Contract Type:** Month-to-month contracts show the highest churn risk, whereas one-year and two-year contracts significantly improve retention.
- **Monthly Charges:** Higher monthly bills (especially in the $70–$100 range) are associated with increased churn density.

## Modeling & Results
The data was preprocessed using One-Hot Encoding (`drop_first=True`), split using stratified sampling (80% train / 20% test), and scaled with `StandardScaler` for linear modeling. Because the dataset is imbalanced, **ROC-AUC** and **Churn Recall** were prioritized over raw accuracy.

| Model | Accuracy | Recall (Churn = 1) | F1-Score (Churn = 1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | 0.74 | **0.79** | **0.62** | **0.8414** |
| **Random Forest (Balanced)** | 0.79 | 0.49 | 0.56 | 0.8215 |

*Logistic Regression outperformed Random Forest in identifying at-risk customers (79% recall vs. 49%) and achieved a higher ROC-AUC score (0.8414).*

## Key Churn Drivers
![Model Evaluation](model_evaluation.png)

- **Factors Reducing Churn:** Longer customer tenure and one/two-year contracts.
- **Factors Increasing Churn:** Fiber optic internet service, electronic check payment method, and higher total charges.

## Tools & Libraries
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn


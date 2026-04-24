# 📊 Customer Churn Prediction

## 🧠 Overview
This project predicts customer churn using machine learning. It includes data cleaning, visualization, model building, and evaluation using Logistic Regression and Random Forest.

---

## 📁 Dataset
- File: `Churn.csv`
- Contains customer details like tenure, charges, and services
- Target variable: **Churn (Yes/No)**

---

## 📊 Exploratory Data Analysis

### Churn Distribution
- Majority customers do NOT churn → indicates class imbalance

### Correlation Heatmap
- Strong relationships between:
  - Tenure & TotalCharges
  - MonthlyCharges & TotalCharges

---

## ⚙️ Models Used
- Logistic Regression (baseline model)
- Random Forest (better performance + feature importance)

---

## 📈 Key Insights
- Customers with higher monthly charges are more likely to churn
- Customers with shorter tenure have higher churn probability
- Contract type significantly impacts churn behavior

---

## 🏆 Top Features Affecting Churn
- MonthlyCharges
- TotalCharges
- Tenure

---

## ▶️ How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python churn_analysis.py
```

---

## 📂 Project Structure

project/
│── churn_analysis.py
│── Churn.csv
│── churn_distribution.png
│── correlation_heatmap.png
│── feature_importance.png
│── README.md

---

## ⚠️ Limitations
- No class balancing (dataset is imbalanced)
- No hyperparameter tuning
- No deployment

---

## 🚀 Future Improvements
- Apply SMOTE for balancing
- Tune models
- Deploy using Streamlit
- Add ROC curve & better metrics

---

## 👤 Author
A. Siddharth

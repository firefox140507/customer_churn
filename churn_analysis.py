# ================================
# Customer Churn Prediction Script
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# -------------------------------
# 1. Load Data
# -------------------------------
def load_data():
    df = pd.read_csv("churn.csv")  # keep dataset in same folder
    return df


# -------------------------------
# 2. Data Cleaning
# -------------------------------
def clean_data(df):
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    df.fillna(df.median(numeric_only=True), inplace=True)

    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    return df


# -------------------------------
# 3. EDA (Visualization)
# -------------------------------
def perform_eda(df):
    print("\nGenerating EDA plots...")

    # Churn Distribution
    sns.countplot(x='Churn', data=df)
    plt.title("Churn Distribution")
    plt.savefig("churn_distribution.png")
    plt.clf()

    # Correlation Heatmap
    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(numeric_only=True), annot=False)
    plt.title("Correlation Heatmap")
    plt.savefig("correlation_heatmap.png")
    plt.clf()


# -------------------------------
# 4. Encoding
# -------------------------------
def encode_data(df):
    le = LabelEncoder()

    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = le.fit_transform(df[col])

    return df


# -------------------------------
# 5. Train-Test Split
# -------------------------------
def split_data(df):
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    return train_test_split(X, y, test_size=0.2, random_state=42)


# -------------------------------
# 6. Scaling
# -------------------------------
def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test


# -------------------------------
# 7. Train Models
# -------------------------------
def train_models(X_train, y_train):
    lr = LogisticRegression()
    rf = RandomForestClassifier()

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    return lr, rf


# -------------------------------
# 8. Evaluate Models
# -------------------------------
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)

    print(f"\n{name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))


# -------------------------------
# 9. Feature Importance
# -------------------------------
def feature_importance(model, feature_names):
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    feat_imp.head(10).plot(kind='bar')
    plt.title("Top Features Affecting Churn")
    plt.savefig("feature_importance.png")
    plt.clf()


# -------------------------------
# MAIN FUNCTION
# -------------------------------
def main():
    df = load_data()

    print("Initial Data Shape:", df.shape)

    df = clean_data(df)
    perform_eda(df)
    df = encode_data(df)

    X_train, X_test, y_train, y_test = split_data(df)
    feature_names = X_train.columns

    X_train, X_test = scale_data(X_train, X_test)

    lr, rf = train_models(X_train, y_train)

    evaluate_model(lr, X_test, y_test, "Logistic Regression")
    evaluate_model(rf, X_test, y_test, "Random Forest")

    feature_importance(rf, feature_names)

    print("\nDone. Check generated plots.")


# -------------------------------
# ENTRY POINT
# -------------------------------
if __name__ == "__main__":
    main()
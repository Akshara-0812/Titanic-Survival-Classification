# 🚢 Titanic Survival Classification

A machine learning project that predicts whether a Titanic passenger survived using demographic and ticket features—built with **leak-free Scikit-Learn pipelines**, feature engineering, 5-fold cross-validation, and model persistence.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📌 Project Overview

This project walks through an end-to-end binary classification workflow on the classic **Titanic dataset** (loaded via Seaborn, 891 passengers, 15 columns):

1. **Exploratory Data Analysis & Cleaning:** Inspect missing values, drop `deck` (~77% missing), and visualize survival rates by sex and passenger class.
2. **Leak-Free Preprocessing:** Use `ColumnTransformer` + `Pipeline` to perform median imputation, scaling (`StandardScaler`), mode imputation, and one-hot encoding (`OneHotEncoder(drop='first')`) **only on training folds** to prevent data leakage.
3. **Model Training & Comparison:** Train and evaluate **Logistic Regression** and **Random Forest** on a stratified 70/30 split (`random_state=42`).
4. **Feature Engineering:** Create `family_size = sibsp + parch + 1` and incorporate embarkation port (`embarked`).
5. **Cross-Validation & Interpretability:** Validate generalization using **5-fold cross-validation** and analyze Random Forest feature importances.
6. **Inference & Persistence:** Run predictions on unseen example passengers and save the trained pipeline and feature list using `joblib`.

---

## 📊 Model Performance Comparison

| Model & Feature Set | Accuracy | Precision | Recall | F1-Score | 5-Fold CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Initial) | 0.795 | 0.755 | 0.689 | 0.721 | — |
| Random Forest (Initial) | 0.821 | 0.802 | 0.709 | 0.753 | — |
| Logistic Regression (Improved) | 0.791 | 0.742 | 0.699 | 0.720 | 0.799 |
| **Random Forest (Improved)** | **0.795** | **0.750** | **0.699** | **0.724** | **0.808** |

---

## 🔍 Key Findings

- **Top Survival Predictors:** `fare` (0.292), `sex_male` (0.263), and `age` (0.259) carried the highest feature importance in the Random Forest model, followed by `family_size` (0.082) and `pclass_3` (0.057). Women and 1st-class passengers had significantly higher survival rates than men in 3rd class.
- **Cross-Validation Winner:** Across 5 leak-free cross-validation folds on the engineered feature set, **Random Forest (0.808)** outperformed **Logistic Regression (0.799)**.
- **Data Leakage Prevention:** Encapsulating `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside Scikit-Learn `Pipeline` objects ensures test-set statistics never leak into training.

---

## 🛠️ Tech Stack

- **Python**
- **Pandas** – data manipulation and feature engineering
- **Seaborn & Matplotlib** – dataset loading and data visualization
- **Scikit-Learn** – pipelines, preprocessing, Logistic Regression, Random Forest, cross-validation, and metrics
- **Joblib** – saving the trained model pipeline (`titanic_model.pkl`) and expected feature list (`titanic_features.pkl`)

---

## 🚀 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/titanic-survival-classification.git
   cd titanic-survival-classification

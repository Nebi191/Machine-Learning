# 💰 Adult Income Prediction: A Strategic Classification Approach

This repository demonstrates a high-performance machine learning workflow to predict whether an individual's annual income exceeds **$50,000** based on US Census data. The project emphasizes handling **class imbalance** and optimizing the **Precision-Recall tradeoff** using state-of-the-art Gradient Boosting frameworks.

## 🚀 Strategic Overview
Predicting high-income earners is an imbalanced classification problem. This project moves beyond simple accuracy to focus on **Recall** for the minority class (High Income), ensuring the model identifies potential targets effectively without sacrificing overall reliability.

## 🛠️ Tech Stack & Methodology
* **Core Models:** Logistic Regression (Baseline), Random Forest, **XGBoost**, and **LightGBM**.
* **Preprocessing:** Custom Scikit-learn pipelines including `StandardScaler` for numerical data and `OneHotEncoder` for categorical features.
* **Optimization:** Extensive hyperparameter tuning via `GridSearchCV`, focusing on regularization ($L1$, $L2$, $\gamma$) and class weighting.
* **Libraries:** Python, Pandas, Scikit-learn, XGBoost, LightGBM, Seaborn.

## 📊 Key Results & Model Evolution
Through iterative tuning of `scale_pos_weight` and tree-specific constraints, the final ensemble/boosting models achieved:

| Metric | Score | Insight |
| :--- | :--- | :--- |
| **Accuracy** | **88%** | High overall reliability. |
| **Sınıf 1 Recall** | **81%** | Successfully captures the majority of high-income earners. |
| **Sınıf 1 Precision** | **66%** | Balanced selective power against false alarms. |

> **Note:** Final optimization favored **LightGBM** due to its superior leaf-wise growth efficiency and speed in handling high-dimensional categorical features.

## 📂 Project Structure
* `data/`: Contains `adult_cleaned.csv`.
* `src/`: Core logic and `preprocessing.py` script.
* `main_xgboost.py`: Final XGBoost implementation with L1/L2 regularization.
* `main_lightgbm.py`: Optimized LightGBM model with leaf-wise constraints.
* `README.md`: Project documentation.

## 📝 Installation & Usage
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Nebi191/Machine-Learning.git](https://github.com/Nebi191/Machine-Learning.git)
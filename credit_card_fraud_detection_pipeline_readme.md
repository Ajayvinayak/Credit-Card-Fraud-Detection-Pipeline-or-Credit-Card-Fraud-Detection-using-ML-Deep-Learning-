# Credit Card Fraud Detection Pipeline

An end-to-end Machine Learning and Deep Learning pipeline built in Python to detect fraudulent credit card transactions on a heavily imbalanced dataset (**99.83% Non-Fraud** vs. **0.17% Fraud**).

---

## Project Overview

Standard classification models often fail on severely skewed datasets because accuracy becomes a misleading metric. This project addresses class imbalance and data leakage by applying proper preprocessing, outlier removal, dimensionality reduction, and **in-pipeline resampling** during cross-validation, comparing traditional Scikit-Learn classifiers against Keras Sequential neural networks.

---

## Key Methodologies & Best Practices

To avoid common pitfalls when working with imbalanced datasets, this project strictly follows three core rules:
1. **Never test on resampled data:** Final evaluation is always performed on the original, unresampled holdout test set.
2. **Resample during cross-validation, not before:** `SMOTE` and `NearMiss` are applied inside `imbalanced-learn` pipelines within each `StratifiedKFold` split to prevent data leakage.
3. **Use meaningful metrics over accuracy:** Performance is evaluated using Confusion Matrices, Precision, Recall, F1-Score, ROC-AUC, and Precision-Recall Curves.

---

## Pipeline Architecture

1. **Data Ingestion & EDA:**
   - Loaded `creditcard.csv` (284,807 transactions, 31 features, zero missing values).
   - Analyzed class distribution (`Class` 0 vs. 1) and transaction amount distributions (mean $\approx$ USD 88).
2. **Preprocessing & Outlier Removal:**
   - Scaled `Amount` and `Time` using `RobustScaler` to minimize sensitivity to outliers (other `V1`–`V28` features are pre-scaled PCA components).
   - Removed extreme fraud outliers on the most negatively correlated features (`V14`, `V12`, `V10`) using the **Interquartile Range (IQR)** method.
3. **Dimensionality Reduction & Clustering:**
   - Visualized cluster separability on a balanced subsample using **t-SNE**, **PCA**, and **TruncatedSVD**.
4. **Stratified Splitting & Resampling:**
   - Partitioned the dataset using `StratifiedKFold` (5 folds) to preserve the original class ratio.
   - Applied both **Random Undersampling (`NearMiss`)** and **Synthetic Oversampling (`SMOTE`)** inside `imblearn.pipeline.make_pipeline`.
5. **Model Training & Hyperparameter Tuning:**
   - Trained and tuned **Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Support Vector Classifier (SVC)**, and **Decision Tree** using `GridSearchCV` and `RandomizedSearchCV`.
   - Built and trained **Keras Sequential Neural Networks** (Dense layers with ReLU/Softmax activations, Adam optimizer, `sparse_categorical_crossentropy` loss) on both undersampled and SMOTE-oversampled training data.
6. **Evaluation:**
   - Plotted Learning Curves, ROC Curves, Precision-Recall Curves, and Confusion Matrices on the untouched holdout set.

---

## Results (SMOTE + Keras Neural Network)

Evaluated on the unresampled holdout test set (**56,961 transactions**):

**Confusion Matrix (without normalization):**
```text
[[56851    12]
 [   33    65]]
```

| Metric | Score |
| :--- | :--- |
| **Accuracy** | 99.92% |
| **Precision** | 84.42% |
| **Recall** | 66.33% |
| **F1-Score** | 74.29% |

---

## Tech Stack & Libraries

- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Preprocessing:** `scikit-learn`
- **Imbalanced Data Handling:** `imbalanced-learn` (`SMOTE`, `NearMiss`, `imbalanced_make_pipeline`)
- **Deep Learning:** `tensorflow`, `keras`
- **Statistics & Utilities:** `scipy`, `collections`, `itertools`, `time`

---

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn tensorflow keras scipy
   ```
3. **Add the dataset:**
   Place `creditcard.csv` in `../input/creditcard.csv` (or update the path in the first cell of `FRAUD_DETECTION.ipynb`).
4. **Launch the notebook:**
   ```bash
   jupyter notebook FRAUD_DETECTION.ipynb
   ```

---

## References

- *Hands-On Machine Learning with Scikit-Learn & TensorFlow* by Aurélien Géron (O'Reilly, 2017)
- *Machine Learning - Over- & Undersampling - Python / Scikit / Scikit-Imblearn* by Coding-Maniac
- *auprc, 5-fold c-v, and resampling methods* by Jeremy Lane (Kaggle Notebook)
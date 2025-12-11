# Breast Cancer Classification

This repository contains a complete end‑to‑end analysis of the **Breast Cancer Wisconsin (Diagnostic)** dataset. The goal is to build and compare machine‑learning models that distinguish between **malignant** and **benign** tumors, and to explore the structure of the data with clustering methods.

All of the work is contained in a single Jupyter notebook:

- `Breast Cancer Classification.ipynb`


---

## Project Overview

The notebook walks through a full workflow:

1. **Data loading & exploration**
   - Load the Breast Cancer Wisconsin (Diagnostic) dataset (via `ucimlrepo` / scikit‑learn interface).
   - Inspect feature distributions and class balance.
   - Visualize relationships between selected features.

2. **Preprocessing & feature engineering**
   - Handle the feature matrix and target labels.
   - Scale features with `StandardScaler`.
   - Perform basic feature selection to compare models trained on:
     - The **full feature set**.
     - A **reduced feature set** based on domain‑motivated or correlation‑based selection.

3. **Supervised learning (classification)**
   The following classifiers are trained and tuned:
   - **Logistic Regression**
   - **Support Vector Machine (SVC)**
   - **k‑Nearest Neighbors (KNN)**
   - **Multi‑Layer Perceptron (MLP) neural network**

   For each model, the notebook uses **nested cross‑validation** and **Optuna** for hyperparameter optimization, and reports metrics such as:
   - Accuracy
   - Confusion matrix
   - Precision, recall, F1‑score (per class)

4. **Unsupervised learning (clustering)**
   - **K‑Means clustering**
   - **Hierarchical clustering** with different linkage criteria

   Clustering quality is evaluated with label‑invariant metrics, for example:
   - Adjusted Rand Index (ARI)
   - Rand Index (RI)
   - Mutual Information (MI)
   - Silhouette score
   - Davies–Bouldin index

   The notebook also compares clustering structure with and without feature selection.

5. **Model comparison & conclusions**
   - Compare supervised models on cross‑validated performance.
   - Analyze the effect of feature selection on accuracy and robustness.

---

## How to Run the Notebook

1. **Clone the repository**

   ```bash
   git clone https://github.com/douae-kbl/breast-cancer-classification.git
   cd breast-cancer-classification
   ```

2. **Install dependencies** (see the Requirements section above).
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy optuna ucimlrepo
```


4. Open `Breast Cancer Classification.ipynb` and run the cells from top to bottom.

> ⚠️ Some sections use nested cross‑validation with hyperparameter tuning and may take a while to run, depending on your hardware and the number of Optuna trials you keep enabled.

---

## Results (High‑Level Summary)

- Supervised models achieve **high accuracy** on distinguishing malignant vs. benign tumors, with SVM / MLP typically among the strongest performers.
- Feature selection allows us to compare the **trade‑off between model simplicity and performance**, often retaining strong accuracy with fewer features.
- Clustering methods (K‑Means, hierarchical clustering) partially recover the malignant/benign structure and are evaluated using ARI, silhouette score, and other clustering metrics.

For exact numbers, figures, and confusion matrices, see the final sections of the notebook.


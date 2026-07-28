# Early Hospital Readmission Predictor

Predicting early (**< 30 day**) hospital readmission for diabetic patients using a full machine-learning pipeline on 101,766 patient encounters.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iPl8izeJhEu7NPJYMTUgJEv9lK_G71Jr)

> Course project — DSCI 633: Foundations of Data Science, Rochester Institute of Technology.

---

## Problem

Early hospital readmissions are costly and often preventable. This project builds a model to flag diabetic patients at risk of readmission within 30 days of discharge — a classic **imbalanced classification** problem where the minority class (early readmission) is only **11%** of the data, and where **recall matters far more than accuracy** (missing an at-risk patient is worse than a false alarm).

## Dataset

- **101,766 patient encounters**, 50 features (demographics, diagnoses, labs, medications)
- Target: `readmitted` collapsed into a binary `readmitted_binary` (1 = readmitted < 30 days, 0 = not)
- Severe class imbalance: **89% / 11%**

## Pipeline

**1. Data exploration & cleaning**
- Randomized row order to remove ordering bias; verified no critical duplicates
- Missing-value analysis: dropped columns with > 40% missing (e.g. `weight`, `max_glu_serum`, `A1Cresult`) to avoid unreliable imputation and overfitting

**2. Preprocessing**
- Numeric features: median imputation + standard scaling
- Categorical features: most-frequent imputation + One-Hot Encoding
- Transformations applied consistently across train / validation / test splits

**3. Dimensionality reduction**
- One-Hot Encoding exploded the feature space, so applied **PCA**
- Compressed to **166 principal components retaining 95% of variance** — reducing model complexity and overfitting risk

**4. Class balancing**
- Applied **SMOTE** to the training set *after* PCA, synthesizing minority-class samples to correct the 89/11 imbalance into a balanced 50/50 training distribution

**5. Model training & tuning**
- **GridSearchCV** with cross-validation across five classifiers
- Optimized on **F1-score**, not accuracy, to prioritize balanced performance on the minority class

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.63 | 0.16 | **0.53** | **0.24** |
| Decision Tree | 0.54 | 0.13 | 0.55 | 0.21 |
| Random Forest | 0.73 | 0.16 | 0.34 | 0.22 |
| KNN | 0.52 | 0.13 | 0.60 | 0.22 |
| Gradient Boosting | 0.69 | 0.16 | 0.42 | 0.23 |

**Key finding:** **Logistic Regression was the best-balanced model** — Class-1 recall of 0.53 (validation) / 0.56 (test) and the highest stable F1. Random Forest and Gradient Boosting had higher accuracy but poor minority-class recall, making them **misleading for medical prediction** — a model that misses half of at-risk patients isn't useful no matter how "accurate" it looks.

## Key takeaway

On imbalanced medical data, **accuracy is a metric that lies**. The whole pipeline — SMOTE, F1 optimization, recall focus — exists to build a model that actually catches at-risk patients rather than one that looks good on paper.

## Tech Stack

Python · scikit-learn · pandas · NumPy · Matplotlib · imbalanced-learn (SMOTE) · Jupyter / Google Colab

## Repository Contents

| File | Description |
|---|---|
| `Early_Hospital_Readmission_Predictor.ipynb` | Full analysis notebook |
| `diabetic_data.csv` | Source dataset (101,766 records) |
| `IDS_mapping.csv` | ID-to-description mappings |
| `Project_Report.pdf` | Detailed written report |
| `Project_PPT.pdf` | Presentation slides |
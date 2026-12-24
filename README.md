# Insurance Cross-Selling Propensity Model (Kaggle Competition — UBA)

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-2C5282?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-3B6EA5?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-3B6EA5?style=flat-square)
![Metric](https://img.shields.io/badge/Metric-ROC--AUC-0F766E?style=flat-square)

An end-to-end machine learning scoring pipeline built to predict the probability that existing health insurance policyholders will purchase vehicle insurance (**cross-selling propensity**). Developed as a team Kaggle competition for *Introduction to Data Science* (University of Buenos Aires — FCE, May 2026).

> **My Role & Core Contributions:** I independently designed, iterated, and tuned the **Random Forest pipeline (V1 to V5 with automated 5-Fold Stratified CV)** and engineered the **final multi-model probability ensemble** combining four distinct algorithm families.

---

## 1. Business Problem

Acquiring new insurance customers is significantly more expensive than cross-selling additional policies to an existing portfolio. Given a policyholder database of **381,109 health insurance clients** (304,887 train / 76,222 test), the objective is to output calibrated purchase probabilities (`Response` $\in [0, 1]$) rather than hard binary labels, enabling commercial teams to:

- **Rank and prioritize outbound leads** by expected conversion propensity.
- **Optimize marketing spend** by targeting high-propensity segments instead of mass campaigns.
- **Identify structural conversion drivers** (prior coverage, vehicle damage history, asset age, and sales channel).

**Evaluation Metric:** Area Under the ROC Curve (**ROC-AUC**) on predicted probabilities.

---

## 2. Dataset Overview

| Attribute | Detail |
| :--- | :--- |
| **Training Set** | 304,887 rows $\times$ 11 columns (0 missing values) |
| **Test Set** | 76,222 rows $\times$ 10 columns (0 missing values) |
| **Target (`Response`)** | Binary (`1`: Interested in vehicle insurance, `0`: Not interested) |
| **Class Balance** | **87.74%** negative (267,519) vs. **12.26%** positive (37,368) — **7.16:1 imbalance** |
| **Features (10)** | `Gender`, `Age`, `Driving_License`, `Region_Code`, `Previously_Insured`, `Vehicle_Age`, `Vehicle_Damage`, `Annual_Premium`, `Policy_Sales_Channel`, `Vintage` |

> *Note: Raw CSV files and Kaggle submission outputs are excluded from version control via `.gitignore`.*

---

## 3. Modeling Strategy & Results

To maximize ranking stability on unseen data, our team trained four diverse model architectures under **5-Fold Stratified Cross-Validation** optimizing `roc_auc`, and blended their predicted probabilities into a final ensemble.

### Cross-Validation Comparison & Ensemble Weights

| Model | Key Preprocessing & Tuning | 5-Fold CV ROC-AUC | Ensemble Weight |
| :--- | :--- | :---: | :---: |
| **LightGBM** | Frequency & target encoding (17 features), `scale_pos_weight=7.16`, `RandomizedSearchCV` (150 fits) | **0.85960** | 20% |
| **XGBoost** | `ColumnTransformer` (OHE + StandardScaler), `n_estimators=500`, `lr=0.03`, `max_depth=6`, L2 reg (`lambda=5`) | **0.85889** | 20% |
| **Random Forest** *(My Track)* | `Pipeline` + `ColumnTransformer`, `RandomizedSearchCV` (150 fits): `n_estimators=300`, `max_depth=15`, `min_samples_leaf=4`, `max_features='log2'` | **0.85600** | **45%** |
| **Logistic Regression** | L2 regularization (`C=100`, `saga`, `class_weight='balanced'`) + 4 economic interaction terms | **0.83739** | 15% |
| **Final Weighted Ensemble** *(My Track)* | Weighted probability blend across Bagging, Boosting, and Linear families (`submission_ensamble_V5.csv`) | *Weighted Blend* | **100%** |

![Model Comparison and Ensemble Weights](images/model_comparison.png)

### Random Forest Iterative Progression (V1 to V5)

My Random Forest track followed a structured experimental loop to balance bias, variance, and validation rigor:

1. **V1 — Baseline (`0.8552` holdout ROC-AUC):** Binary/ordinal encoding (`Gender`, `Vehicle_Damage`, `Vehicle_Age`), `max_depth=10`, `class_weight='balanced'`.
2. **V2 — Depth & Trees (`0.8557` holdout ROC-AUC):** Increased capacity to `max_depth=12` and `n_estimators=200`.
3. **V3 — Leaf & Feature Regularization (`0.8563` holdout ROC-AUC):** Scaled to `n_estimators=300` while constraining `min_samples_leaf` and `max_features`.
4. **V4 — Manual Feature Engineering Test (`0.8559` holdout ROC-AUC):** Engineered domain interaction features (e.g., `Vehicle_Damage` $\times$ `Previously_Insured`); validation showed Random Forest already captured those splits non-linearly, so redundant features were pruned to avoid variance inflation.
5. **V5 — Automated 5-Fold Stratified CV (`0.85600` CV ROC-AUC):** Refactored into a leak-free scikit-learn `Pipeline` (`ColumnTransformer` + `RandomizedSearchCV`, 30 candidates $\times$ 5 folds = 150 fits) to obtain a robust out-of-sample estimate and reproducible test scoring.

---

## 4. Key Business Drivers & Takeaways

Standardized coefficients from the L2 Logistic Regression model and Pearson correlations from EDA highlight clear commercial patterns:

![Key Propensity Drivers](images/feature_drivers.png)

- **Prior Coverage is the Primary Filter:** Customers who already hold vehicle insurance (`Previously_Insured = 1`) show strong negative correlation ($r = -0.34$, $\beta = -2.27$) and almost zero conversion probability—they should be excluded from outbound calling lists immediately.
- **Past Vehicle Damage Drives Demand:** Policyholders with prior vehicle damage (`Vehicle_Damage = Yes`) exhibit the strongest positive propensity ($r = +0.35$, $\beta = +2.60$), representing the highest-ROI target segment when uninsured.
- **Vehicle Lifecycle Matters:** Brand-new vehicles (`< 1 Year`, $\beta = -0.81$) convert significantly less than older vehicles (`1–2 Years` and `> 2 Years`), reflecting higher perceived risk and renewal windows as cars age.
- **Why Blending Diverse Models Worked:** Combining tree-based bagging (Random Forest), gradient boosting (XGBoost & LightGBM), and a regularized linear model (Logistic Regression) reduced prediction variance and stabilized probability ranking across edge cases.

---

## 5. Repository Structure

```text
insurance-cross-selling-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── images/
│   ├── model_comparison.png
│   └── feature_drivers.png
└── notebooks/
    ├── 01_logistic_regression_kfold.ipynb
    ├── 02_random_forest_kfold.ipynb
    ├── 03_lightgbm_kfold.ipynb
    ├── 04_xgboost_kfold.ipynb
    └── 05_model_ensemble.ipynb
```

---

## 6. How to Run

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/maximoLopardo/insurance-cross-selling-ml.git
   cd insurance-cross-selling-ml
   pip install -r requirements.txt
   ```
2. Place `competencia_icd_seguros_train.csv` and `competencia_icd_seguros_test.csv` inside a local `data/` directory and update the file paths at the top of each notebook.
3. Run notebooks `01` through `04` to generate individual test probability predictions, then run `05_model_ensemble.ipynb` to produce the final weighted blend.

---

## 7. Future Improvements

- **Out-of-Fold (OOF) Stacking & Weight Optimization:** Store OOF predictions for every base model to optimize ensemble weights programmatically (e.g., `scipy.optimize` or a meta-learner) and compute exact local CV ROC-AUC for the ensemble itself.
- **Strict In-Fold Target Encoding:** Move frequency and target encoding steps inside a scikit-learn `Pipeline` / `TargetEncoder` to eliminate any potential target leakage across CV folds.
- **Probability Calibration:** Apply isotonic or Platt scaling (`CalibratedClassifierCV`) to convert raw ranking scores into well-calibrated expected conversion rates for pricing and campaign ROI simulations.
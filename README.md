# Task 4 — Predicting Insurance Claim Amounts

`Type: Regression` · `Status: Complete`

---

## 1. Objective
Estimate medical insurance charges (`charges`) based on personal data.

## 2. Dataset

| | |
|---|---|
| **Name** | Medical Cost Personal Datasets |
| **Source** | Originally compiled for *Machine Learning with R* (Brett Lantz) |
| **Kaggle listing** | [kaggle.com/datasets/mirichoi0218/insurance](https://www.kaggle.com/datasets/mirichoi0218/insurance) |
| **Rows / Columns** | 1,338 rows × 7 columns (1,337 after deduplication) |
| **Local file** | `data/insurance.csv` |
| **Target** | `charges` (continuous, USD) |

**Columns:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`.

## 3. Approach
1. **Cleaning** — confirmed zero missing values; removed one duplicate row.
2. **EDA** — distribution of `charges` (raw vs. log-transformed), `smoker` vs. `charges`, and
   `age`/`bmi` vs. `charges` scatter plots colored by smoking status.
3. **Encoding** — one-hot encoded `sex`, `smoker`, `region`.
4. **Modeling** — the required **Linear Regression**, plus a **Random Forest Regressor** as a
   benchmark to test for non-linear/interaction effects.
5. **Evaluation** — MAE, RMSE, R², and residual diagnostics on the linear model.

## 4. Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression *(required model)* | $4,177.05 | $5,956.34 | 0.807 |
| **Random Forest** *(benchmark)* | **$2,431.51** | **$4,253.22** | **0.902** |

## 5. Key Insights
- **Smoking status is by far the largest driver of charges** — the linear model implies smokers are
  billed roughly $23,000–24,000 more on average than non-smokers, all else equal.
- BMI's effect on charges is much steeper *among smokers* than non-smokers — an interaction effect
  the linear model can't represent but the Random Forest implicitly captures, explaining its lower error.
- Residual analysis shows heteroscedasticity (a funnel-shaped spread) driven by the smoker subgroup.
- Region and number of children have only minor effects on cost.
- **Caveat:** charges here are billed amounts, not insurer-paid claims net of policy terms — a real
  actuarial model needs claims-level data and more features (prior conditions, claims history).

## 6. Repository Contents
```
Task4_Insurance_Claim_Prediction/
├── Insurance_Claim_Prediction.ipynb   # Executed notebook — code, plots, and written analysis
├── Insurance_Claim_Prediction.html    # Static HTML export for quick preview without Jupyter
├── data/insurance.csv                 # Source dataset
└── README.md                          # This file
```

## 7. How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Insurance_Claim_Prediction.ipynb   # Run All Cells
```

## 8. Skills Demonstrated
Regression modeling (linear & ensemble) · log-transform for skewed targets · interaction discovery
via visualization · MAE/RMSE/R² evaluation · residual diagnostics

## 9. Author
**Huzaifa Himad** — Data Science & Analytics Intern, DevelopersHub Corporation (DHC-2724)

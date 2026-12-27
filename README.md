# Monthly Product Sales Regression & Classical Assumption Audit

> **ML & Modeling** · `OLS + STATS`

Multiple linear regression modeling promotion spend, salesforce size, and pricing across 100 monthly records, cross-verified manually via deviation-score normal equations.

## Key Metrics
- **94.40%** — Test Prediction Accuracy
- **0.8857** — Model R² (F = 248.0)

## Tech Stack
`Python` · `Statsmodels` · `SciPy` · `OLS` · `Cook's Distance`

## Problem Statement
Management needed quantified marginal effects of promotion budget (X1), salesforce headcount (X2), and product price (X3) on monthly unit sales (Y) with statistically valid inference.

## Pipeline & Architecture
```text
100x5 Dataset -> IQR & Z-Score Check -> OLS Fit (Y = 264.073 + 5.804X1 + 11.382X2 - 1.476X3) -> Manual Deviation-Score Matrix Verification -> Assumption & Holdout Suite
```

## Methodology & Key Decisions
1. Verified exact agreement (np.allclose = true) between Statsmodels OLS and manual normal equations solved via np.linalg.solve.
2. Standardized variables to z-scores, proving salesforce headcount had the strongest impact (beta = 0.717), followed by price (-0.444) and promotion (0.409).
3. Ran influence diagnostics (studentized residuals, leverage, Cook's distance) and full classical tests: Breusch-Pagan (p = 0.3912), Durbin-Watson (1.648), and VIF (~1.00).

## Results & Impact
Achieved 5.60% MAPE (94.40% accuracy) and R² = 0.9028 on the 20-sample test split, with 84% of predictions within 10% error.

## Presentation Slides
- Download / view deck: [`Monthly_Sales_Multiple_Regression_OLS.pptx`](Monthly_Sales_Multiple_Regression_OLS.pptx)

---

Part of **[Rahma Aulia Azzahra Laeho's Data Science & ML Portfolio](https://github.com/Day07ra/portfolio)** · S1 Sains Data, Universitas Teknologi Yogyakarta (GPA 4.00)

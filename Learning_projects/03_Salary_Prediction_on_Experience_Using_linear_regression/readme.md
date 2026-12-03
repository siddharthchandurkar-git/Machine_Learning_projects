# Salary Prediction Using Years of Experience (Simple Linear Regression)

An end-to-end machine learning project implementing **Simple Linear Regression** from scratch using `scikit-learn`. This project covers Exploratory Data Analysis (EDA), statistical visualization, model training, residual diagnostics, evaluation metrics, and a custom prediction function that verifies the learned mathematical parameters ($w$ and $b$).

---

## Project Overview

The goal of this project is to model the linear relationship between an employee's **Years of Experience** ($x$) and their **Salary** ($y$) using the hypothesis function:

$$\hat{y} = wx + b$$

Where:
* **$w$ (Weight / Slope):** The additional salary earned per year of experience.
* **$b$ (Bias / Intercept):** The baseline starting salary at $0$ years of experience.

---

## Dataset Details

* **Source:** Standard Simple Linear Regression Salary Dataset (`Salary_Data.csv`)
* **Total Records:** 30 rows
* **Features ($X$):** `YearsExperience` (Continuous, ranging from `1.1` to `10.5` years)
* **Target ($y$):** `Salary` (Continuous, ranging from `$37,731` to `$122,391`)
* **Missing Values:** 0 (Clean dataset)

### Descriptive Statistics

| Metric | YearsExperience | Salary ($) |
| :--- | :---: | :---: |
| **Count** | 30 | 30 |
| **Mean** | 5.31 | 76,003.00 |
| **Std Dev** | 2.84 | 27,414.43 |
| **Min** | 1.10 | 37,731.00 |
| **25%** | 3.20 | 56,720.75 |
| **50% (Median)** | 4.70 | 65,237.00 |
| **75%** | 7.70 | 100,544.75 |
| **Max** | 10.50 | 122,391.00 |

---

## Step-by-Step Workflow

1. **Data Ingestion & Inspection:** Loaded the dataset via Pandas and verified column names (`YearsExperience`, `Salary`) and data types.
2. **Exploratory Data Analysis (EDA):**
   * Computed summary statistics (`df.describe()`) and the Pearson correlation matrix (`df.corr()`), revealing a strong positive linear correlation of **$0.9782$**.
   * Plotted a **Histogram with KDE** for `YearsExperience` to examine feature distribution.
   * Plotted a **Boxplot** for `Salary` to verify the absence of extreme outliers that could skew Ordinary Least Squares (OLS) error minimization.
3. **Train-Test Split:** Split the dataset into **80% training (24 samples)** and **20% testing (6 samples)** using `random_state=2`.
4. **Model Training:** Trained `LinearRegression()` from `sklearn.linear_model` on the training set to minimize the Mean Squared Error cost function $J(w, b)$.
5. **Visualization & Diagnostics:**
   * **Regression Line Plot:** Plotted the actual scatter points against the fitted regression line.
   * **Residual Plot:** Plotted prediction residuals ($y_{\text{test}} - \hat{y}$) against predicted values to inspect error variance around zero.
6. **Custom Predictor Function:** Built `predict_salary(years_exp)` to output formatted predictions while manually computing $(w \times x) + b$ to confirm alignment with `lr.predict()`.

---

## Model Parameters & Evaluation Results

### Learned Parameters
* **Weight / Slope ($w$):** `$9,569.59` per year of experience
* **Bias / Intercept ($b$):** `$24,393.17` base salary

### Test Set Performance Metrics

| Metric | Score | Interpretation |
| :--- | :---: | :--- |
| **Mean Absolute Error (MAE)** | `6,802.78` | Average absolute prediction error in dollars |
| **Mean Squared Error (MSE)** | `56,137,510.00` | Average squared error (closely tied to Cost Function $J$) |
| **Root Mean Squared Error (RMSE)** | `7,492.50` | Standard deviation of prediction errors in dollar units |
| **$R^2$ Score** | `0.8887` | Model explains **88.87%** of variance in unseen test salaries |
| **Adjusted $R^2$ Score** | `0.8609` | Variance explained adjusted for predictor count |

---

## Sample Predictions

Using the custom `predict_salary()` function:

```text
Experience: 0 years
Formula: (9569.59 * 0) + 24393.17 = $24,393.17
Model Prediction: $24,393.17

Experience: 4.5 years
Formula: (9569.59 * 4.5) + 24393.17 = $67,456.31
Model Prediction: $67,456.31

Experience: 12 years
Formula: (9569.59 * 12) + 24393.17 = $139,228.21
Model Prediction: $139,228.21
```

---

## Tech Stack

* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`

---

## Files in This Repository

* `EDA_&_Salary_Prediction_Using_Years_of_Experience_using_Linear_Regression.ipynb` — Complete Jupyter Notebook containing EDA, visualizations, model training, evaluation metrics, and the custom prediction function.
* `README.md` — Project documentation and output summary.

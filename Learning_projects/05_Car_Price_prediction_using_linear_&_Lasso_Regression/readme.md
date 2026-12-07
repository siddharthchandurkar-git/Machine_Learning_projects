# Car Price Prediction using Linear Regression and Lasso Regression

## Project Overview

This project uses machine learning regression models to estimate the selling price of a used car based on its attributes. I built and evaluated two models:

- Linear Regression
- Lasso Regression

The project was completed as part of my **Building My AI/ML Foundations — 100 Days of Learning** series.

## Objective

The objective is to predict a car's `Selling_Price` using multiple input features, including its manufacturing year, present price, kilometres driven, fuel type, seller type, transmission type, and previous ownership.

This project provided hands-on practice with multiple-feature regression, data preprocessing, categorical feature encoding, model training, and model evaluation.

## Dataset

The notebook loads the dataset from a CSV file named `car data.csv`.

- **Rows:** 301
- **Columns:** 9
- **Target variable:** `Selling_Price`
- **Missing values:** None were found during the notebook's missing-value check.

### Features used

| Feature | Description |
|---|---|
| `Year` | Year the car was manufactured |
| `Present_Price` | Present price of the car |
| `Kms_Driven` | Distance driven by the car, in kilometres |
| `Fuel_Type` | Fuel category of the car |
| `Seller_Type` | Whether the seller is a dealer or an individual |
| `Transmission` | Manual or automatic transmission |
| `Owner` | Previous ownership count/category as recorded in the dataset |

`Car_Name` was excluded from the input features, and `Selling_Price` was used as the target variable.

## Tools and Libraries

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

### 1. Data loading and exploration

- Loaded the CSV dataset into a Pandas DataFrame.
- Inspected the first few records, dataset dimensions, column data types, and descriptive statistics.
- Checked for missing values.
- Examined the distribution of the categorical columns: `Fuel_Type`, `Seller_Type`, and `Transmission`.

### 2. Data preprocessing

The categorical columns were converted into numeric values using the following mappings:

| Column | Original category | Encoded value |
|---|---|---:|
| `Fuel_Type` | Petrol | 0 |
| `Fuel_Type` | Diesel | 1 |
| `Fuel_Type` | CNG | 2 |
| `Seller_Type` | Dealer | 0 |
| `Seller_Type` | Individual | 1 |
| `Transmission` | Manual | 0 |
| `Transmission` | Automatic | 1 |

The `Car_Name` column was dropped from the feature set. The target variable was `Selling_Price`.

### 3. Train-test split

The data was split using Scikit-learn's `train_test_split`:

- Test size: 10%
- Random state: 2

### 4. Model training

Two regression models were trained on the training data:

1. **Linear Regression** — used to model the relationship between the input features and the selling price.
2. **Lasso Regression** — a linear regression model with L1 regularization, which penalizes large coefficients and can shrink some coefficients towards zero.

### 5. Model evaluation

The models were evaluated on both training and testing data using the R² score. Scatter plots were also created to compare actual and predicted selling prices for the training and testing sets.

## Results

| Model | Training R² | Testing R² |
|---|---:|---:|
| Linear Regression | 0.8799 | 0.8366 |
| Lasso Regression | 0.8428 | 0.8709 |

On this particular train-test split, Lasso Regression achieved a higher testing R² score than Linear Regression. This is an observation from one split, not proof that Lasso will perform better on other samples.

## Key Learnings

- Understood how multiple input features can be used to predict a continuous target.
- Practised exploring a dataset and checking its structure, data types, descriptive statistics, and missing values.
- Converted categorical values into numeric representations for model training.
- Trained and evaluated Linear Regression and Lasso Regression models.
- Compared training and testing R² scores to understand model performance.
- Created scatter plots to visually compare actual and predicted values.
- Studied the idea of **vectorization**: expressing calculations over arrays or matrices so operations can be performed in batches rather than through explicit Python loops.

### Vectorization: learning note

For multiple-feature linear regression, predictions can be expressed as a matrix operation:

`ŷ = Xw + b`

Here, `X` is the feature matrix, `w` is the vector of model weights, and `b` is the bias term. This notation represents predictions for multiple observations together.

In this notebook, the models were trained with Scikit-learn's `fit()` and `predict()` methods. I studied vectorization as part of the learning module; I have not manually implemented the regression calculations using NumPy in this project.

## Future Improvements

- Use one-hot encoding for nominal categories such as fuel type and transmission instead of assigning numeric category codes.
- Scale numerical features when using Lasso Regression, preferably within a Scikit-learn Pipeline.
- Use cross-validation to compare model performance across multiple data splits.
- Evaluate additional metrics such as MAE and RMSE.
- Inspect residuals and experiment with feature selection and regularization strength.
- Implement the prediction calculation using NumPy matrix multiplication to practise vectorization directly.

## Repository Structure

```text
Car-Price-Prediction/
├── Car_Price_Prediction.ipynb
├── car data.csv
└── README.md
```

## Disclaimer

This is an educational machine learning project. The model's predictions are based on the dataset and the preprocessing choices used in the notebook. They should not be treated as professional vehicle valuations or financial advice.

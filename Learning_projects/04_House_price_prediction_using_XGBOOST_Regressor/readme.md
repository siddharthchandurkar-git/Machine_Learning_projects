# House Price Prediction Using XGBoost Regressor

## Project Overview

This project focuses on predicting house prices using **XGBoost Regressor**, a supervised Machine Learning algorithm based on gradient-boosted decision trees.

The project uses the Boston Housing Dataset and explores how different housing and neighbourhood-related factors influence house prices.

The objective is to build a regression model that learns patterns from historical housing data and predicts property prices based on multiple input features.

## Objective

To develop a Machine Learning regression model that predicts house prices using various features describing residential properties and their surrounding areas.

- **Input:** Housing and neighbourhood-related attributes.
- **Target:** Median house price (`price`).

## Dataset Description

The project uses the Boston Housing Dataset.

- Total observations: 506
- Input features: 13
- Target variable: 1
- Total columns: 14

### Features

| Feature | Description |
|---|---|
| CRIM | Per capita crime rate by town |
| ZN | Proportion of residential land zoned for large lots |
| INDUS | Proportion of non-retail business acres |
| CHAS | Charles River dummy variable |
| NOX | Nitric oxide concentration |
| RM | Average number of rooms per dwelling |
| AGE | Proportion of owner-occupied units built before 1940 |
| DIS | Weighted distance to employment centres |
| RAD | Index of accessibility to radial highways |
| TAX | Property tax rate |
| PTRATIO | Pupil-teacher ratio by town |
| B | Dataset's historical demographic-derived variable |
| LSTAT | Percentage of lower-status population |
| price | Median value of owner-occupied homes (target) |

**Note:** The Boston Housing Dataset has documented ethical and methodological limitations, including problematic demographic variables. It is used here as a historical educational dataset, not as a recommended basis for real-world housing decisions.

## Technologies & Libraries Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook
- Google Colab

## Project Workflow

The project follows these steps:

1. **Data Collection:** Loaded the Boston Housing Dataset using Pandas.
2. **Data Exploration:** Examined dataset dimensions, statistical information and feature distributions.
3. **Data Quality Check:** Checked for missing values.
4. **Feature Analysis:** Explored relationships between variables using correlation analysis and a heatmap.
5. **Data Preparation:** Separated independent variables (features) and the dependent variable (target).
6. **Train-Test Split:** Divided the dataset into training and testing sets using an 80:20 ratio.
7. **Model Training:** Trained an XGBoost Regressor using the training data.
8. **Model Evaluation:** Evaluated performance using R² Score and Mean Absolute Error.
9. **Visualization:** Compared actual and predicted house prices.

## Machine Learning Algorithm

### XGBoost Regressor

XGBoost (Extreme Gradient Boosting) is an ensemble Machine Learning algorithm that builds multiple decision trees sequentially.

Each new tree attempts to improve upon the predictions made by the existing ensemble by learning patterns in the remaining errors.

Unlike a single decision tree, XGBoost combines multiple trees to produce a stronger predictive model.

In this project, the XGBoost Regressor was implemented using:

```python
from xgboost import XGBRegressor

model = XGBRegressor()
model.fit(X_train, Y_Train)
```

## Model Performance

The model was evaluated on both training and testing datasets.

| Evaluation Metric | Training Data | Testing Data |
|---|---:|---:|
| R² Score | 0.999998 | 0.877109 |
| Mean Absolute Error | 0.00806 | 2.24878 |

### Understanding the Results

- **Training R²:** The model achieved an almost perfect fit on the training dataset.
- **Testing R²:** The model achieved an R² score of approximately 87.71% on unseen test data.
- **Testing MAE:** The average absolute prediction error was approximately 2.25 target units.

The substantial difference between training and testing performance suggests potential overfitting and provides an opportunity for further experimentation.

## Visualization

The project includes an actual-versus-predicted price scatter plot to examine how closely the model's predictions align with actual house prices.

## Key Learnings

Through this project, I gained practical experience with:

- Working with a real-world tabular regression dataset.
- Performing Exploratory Data Analysis (EDA).
- Understanding positive and negative feature correlations.
- Preparing data for supervised learning.
- Implementing XGBoost Regressor using Scikit-learn-compatible APIs.
- Understanding the fundamentals of Decision Trees.
- Evaluating regression models using R² Score and MAE.
- Comparing training and testing performance.
- Understanding the possibility of overfitting in Machine Learning models.

## Future Improvements

- Explore Decision Trees in greater depth.
- Understand how XGBoost combines multiple decision trees.
- Experiment with hyperparameter tuning.
- Investigate overfitting and apply regularization.
- Implement cross-validation.
- Compare XGBoost with Linear Regression, Decision Tree and Random Forest regressors.
- Explore feature importance and feature selection.
- Experiment with additional evaluation metrics such as RMSE.

## Repository Structure

```text
House-Price-Prediction-XGBoost/
│
├── House_Price_prediction_using_XGBOOST_Regression.ipynb
├── Boston-house-price-data.csv
└── README.md
```

## Disclaimer

This project is intended for educational purposes and demonstrates the application of XGBoost for a regression problem.

The historical Boston Housing Dataset has known limitations and should not be used for real-world property valuation or decision-making.

---

**Author:** This project is part of my ongoing journey into Machine Learning and AI, where I focus on understanding fundamental concepts, implementing algorithms and learning through practical projects.

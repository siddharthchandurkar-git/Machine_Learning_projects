
# Diabetes Prediction Using Support Vector Machine (SVM)

## Project Overview

This project focuses on building a Machine Learning classification model to predict whether a person is diabetic or non-diabetic based on diagnostic measurements using the **Support Vector Machine (SVM)** algorithm.

The project uses the Pima Indians Diabetes Dataset and implements a supervised learning approach to classify individuals into two categories.

## Objective

To develop a binary classification model that predicts diabetes based on various health-related parameters.

- `0` – Non-Diabetic
- `1` – Diabetic

## Dataset Description

The project uses the **Pima Indians Diabetes Dataset**, which contains 768 records and 9 columns.

### Features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin fold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age of the individual |
| Outcome | Target variable (0 or 1) |

## Technologies & Libraries Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Jupyter Notebook
- Google Colab

## Project Workflow

The project follows these steps:

1. **Data Collection:** Loaded the diabetes dataset using Pandas.
2. **Data Exploration:** Examined the dataset, statistical information, and distribution of diabetic and non-diabetic individuals.
3. **Data Preparation:** Separated independent variables (features) and dependent variable (target).
4. **Feature Standardization:** Applied `StandardScaler` to standardize the input features.
5. **Train-Test Split:** Divided the dataset into training and testing sets using an 80:20 ratio.
6. **Model Training:** Trained a Support Vector Machine classifier using a linear kernel.
7. **Model Evaluation:** Evaluated model performance using accuracy score.
8. **Prediction:** Tested the trained model with a sample input to predict the outcome.

## Machine Learning Algorithm

### Support Vector Machine (SVM)

Support Vector Machine is a supervised Machine Learning algorithm commonly used for classification and regression problems.

In this project, SVM with a **Linear Kernel** is used to classify individuals into diabetic and non-diabetic categories.

The algorithm attempts to identify an optimal decision boundary that separates the two classes.

```python
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)
```

## Model Performance

The model achieved the following accuracy scores:

| Dataset | Accuracy |
|---|---|
| Training Data | 78.34% |
| Testing Data | 77.27% |

The testing accuracy provides an estimate of how well the model performs on unseen data.

## Sample Prediction

A sample input containing eight diagnostic measurements was passed to the trained model.

```python
input_data = (4, 110, 92, 0, 0, 37.6, 0.191, 30)
```

The model predicted:

```text
0
```

**Prediction:** Non-Diabetic.

*Note: This is an educational Machine Learning project and should not be used as a substitute for professional medical diagnosis.*

## Key Learnings

Through this project, I gained practical experience with:

- Understanding supervised Machine Learning.
- Working with classification problems.
- Exploring and analysing datasets using Pandas.
- Separating features and target variables.
- Feature standardization using StandardScaler.
- Splitting datasets into training and testing sets.
- Implementing Support Vector Machine classification.
- Evaluating model performance using accuracy score.
- Making predictions using a trained ML model.

## Future Improvements

- Implement additional evaluation metrics such as Precision, Recall, F1-Score, and Confusion Matrix.
- Experiment with different SVM kernels.
- Perform hyperparameter tuning.
- Implement cross-validation.
- Compare SVM performance with other classification algorithms.
- Improve data preprocessing and feature selection.

## Repository Structure

```text
Diabetes-Prediction-SVM/
│
├── Diabetes_Prediction_Using_Support_Vector_Machine_Algorithm.ipynb
├── diabetes.csv
└── README.md
```

## Author

This project is part of my hands-on journey into Machine Learning.

I am learning Machine Learning and AI by implementing practical projects, experimenting with algorithms, and documenting my progress along the way.

---

**Disclaimer:** This project is intended for educational purposes only. It is not a clinically validated diagnostic system.


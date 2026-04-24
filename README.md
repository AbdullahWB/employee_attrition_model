---
title: Employee Attrition Prediction System
emoji: 👨‍💼
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Employee Attrition Prediction System

A machine learning web application that predicts whether an employee is likely to leave a company.  
The project uses the **IBM HR Analytics Employee Attrition dataset** and provides an interactive **Gradio** interface for prediction.

---

## App Preview

![Employee Attrition Prediction System Screenshot](assets/app_screenshot.jpeg)

---

## Project Overview

Employee attrition is an important business problem because companies want to identify employees who may leave and take action early.  
This system predicts employee attrition using employee profile, salary, work experience, job satisfaction, and performance-related features.

The final model predicts one of two classes:

- **No Attrition** — the employee is likely to stay.
- **Attrition** — the employee may leave the company.

---

## Dataset

**Dataset Name:** IBM HR Analytics Employee Attrition & Performance  
**Source:** Kaggle  
**Problem Type:** Binary Classification  
**Target Column:** `Attrition`

The dataset contains employee-related information such as:

- Age
- Gender
- Department
- Job Role
- Monthly Income
- OverTime
- Business Travel
- Job Satisfaction
- Work Life Balance
- Years at Company
- Years in Current Role
- Years Since Last Promotion
- Years with Current Manager

---

## Machine Learning Workflow

The assignment was solved using a complete machine learning pipeline.

### 1. Data Loading

The dataset was loaded into the notebook and verified using:

- First five rows
- Dataset shape
- Column names
- Data types
- Missing value check
- Duplicate value check

### 2. Data Preprocessing

The project includes several preprocessing steps:

1. Removed duplicate rows.
2. Removed unnecessary columns:
   - `EmployeeNumber`
   - `EmployeeCount`
   - `Over18`
   - `StandardHours`
3. Encoded the target variable:
   - `No = 0`
   - `Yes = 1`
4. Created new engineered features:
   - `IncomePerYearAtCompany`
   - `TotalSatisfaction`
   - `IsYoungEmployee`
   - `LongDistanceFromHome`
5. Handled missing numeric values using median imputation.
6. Handled missing categorical values using most frequent value imputation.
7. Applied outlier treatment using quantile clipping.
8. Scaled numerical features using `StandardScaler`.
9. Encoded categorical features using `OneHotEncoder`.

### 3. Pipeline Creation

A full `scikit-learn` pipeline was created using:

- `ColumnTransformer`
- Numeric preprocessing pipeline
- Categorical preprocessing pipeline
- Random Forest Classifier

This ensures preprocessing and model training happen together in a clean and reusable workflow.

### 4. Primary Model

The selected primary model was:

**Random Forest Classifier**

Random Forest was selected because:

- It works well on tabular datasets.
- It can capture nonlinear patterns.
- It supports class weighting for imbalanced classification.
- It usually performs well for HR-style prediction problems.

### 5. Model Training

The dataset was split using an **80/20 train-test split**:

- 80% training data
- 20% testing data

### 6. Cross-Validation

The model was evaluated using **5-fold Stratified Cross-Validation** with F1-score.

Initial cross-validation result:

```text
Average F1 score: 0.2742
Standard deviation: 0.0866
```

### 7. Hyperparameter Tuning

Hyperparameter tuning was performed using `RandomizedSearchCV`.

Parameters tested included:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_features`
- `class_weight`

Best tuning result:

```text
Best CV F1 score: 0.4871
```

Best parameters:

```python
{
    "model__n_estimators": 300,
    "model__min_samples_split": 2,
    "model__min_samples_leaf": 2,
    "model__max_features": "log2",
    "model__max_depth": 5,
    "model__class_weight": "balanced"
}
```

### 8. Best Model Selection

The final selected model was the tuned Random Forest Classifier.

### 9. Model Evaluation

The final model was evaluated on the test set.

```text
Accuracy:  0.8265
Precision: 0.4630
Recall:    0.5319
F1-score:  0.4950
ROC-AUC:   0.7909
```

The model achieved strong overall accuracy and a reasonable ROC-AUC score.  
Since the dataset is imbalanced, F1-score and recall are important for identifying employees who may actually leave.

---

## Web Application

The Gradio app allows users to enter employee details and receive:

- Prediction class
- Probability of Attrition
- Probability of No Attrition
- Short explanation of the result

Example output:

```text
Final Prediction: No Attrition

Probability of Attrition: 23.33%
Probability of No Attrition: 76.67%

The model predicts that this employee is likely to stay with the company.
```

---

## Project Files

```text
employee-attrition-prediction-system/
│
├── app.py
├── employee_attrition_model.joblib
├── requirements.txt
├── README.md
├── ML_Final_Exam_Employee_Attrition.ipynb
└── assets/
    └── app_screenshot.jpeg
```

---

## Installation and Local Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/employee-attrition-prediction-system.git
cd employee-attrition-prediction-system
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate virtual environment

For Windows:

```bash
venv\Scripts\activate
```

For Mac/Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the app

```bash
python app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://127.0.0.1:7860
```

---

## Requirements

```text
pandas
numpy
scikit-learn==1.6.1
gradio
joblib
```

The `scikit-learn==1.6.1` version is important because the saved model file was trained and exported using the same version.

---

## Hugging Face Deployment

To deploy this project on Hugging Face Spaces:

1. Create a new Hugging Face Space.
2. Select **Gradio** as the SDK.
3. Set the Space visibility to **Public**.
4. Upload these files:
   - `app.py`
   - `employee_attrition_model.joblib`
   - `requirements.txt`
   - `README.md`
   - `assets/app_screenshot.jpeg`
5. Wait for the Space to build.
6. Test the public link in an Incognito/Private browser tab.

---

## Final Exam Submission Links

```text
GitHub Repository Link:
https://github.com/your-username/employee-attrition-prediction-system

Google Colab Link:
https://colab.research.google.com/drive/your-colab-link

Hugging Face Deployment Link:
https://huggingface.co/spaces/your-username/employee-attrition-prediction-system
```

---

## Conclusion

This project successfully implements an end-to-end machine learning solution for employee attrition prediction.  
It includes data preprocessing, feature engineering, model training, cross-validation, hyperparameter tuning, test evaluation, and a deployed Gradio web interface.

# HR Attrition Prediction (Classification)

## Project Overview
This project focuses on predicting employee attrition using Machine Learning classification algorithms. Employee attrition is a critical issue for organizations, and predicting potential attrition helps companies take preventive actions.

The project includes data preprocessing, exploratory data analysis (EDA), feature engineering, model training, and performance evaluation to identify the best-performing classification model.

---

## Dataset
The dataset contains employee-related information used to predict whether an employee will leave the organization.

**Target Variable:**  
- Attrition (Yes / No)

**Key Features Include:**
- Age
- Department
- Job Role
- Monthly Income
- Job Satisfaction
- Work-Life Balance
- Overtime
- Years at Company
- Education
- Marital Status
- Performance Rating

---

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## Project Workflow

### Data Preprocessing
- Checked missing values
- Removed duplicates
- Encoded categorical variables
- Applied feature scaling

### Exploratory Data Analysis (EDA)
- Analyzed feature distributions
- Visualized relationships between variables
- Identified important factors affecting attrition

### Model Building
The following models were implemented:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

### Model Evaluation
Models were evaluated using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Cross-Validation

---

## Results

Model performance comparison:

| Model | Accuracy |
|------|----------|
| Logistic Regression | 67.31% |
| Decision Tree | 72.44% |
| Random Forest | **83.97%** ✅ |
| KNN | 53.85% |
| SVM | 50.00% |

**Best Performing Model:** Random Forest Classifier  
**Best Model Accuracy:** **83.97%**

---

## Future Improvements
Hyperparameter tuning
Feature selection optimization
Model deployment using Streamlit or Flask
Real-time prediction interface

## Author
Saniya Khan

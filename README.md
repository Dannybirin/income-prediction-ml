# Income Prediction ML Project

A machine learning classification project that predicts whether an individual earns above or below $50K per year using the UCI Adult Census dataset.

---

## Overview

This project explores data cleaning, preprocessing, model comparison, and evaluation using multiple machine learning algorithms.

The final selected model was Gradient Boosting, achieving approximately 86% accuracy on the test set.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

---

## Dataset

- Source: UCI Adult Census Dataset
- 32,561 rows
- 15 features
- Binary classification: <=50K vs >50K

---

## Machine Learning Models Tested

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Random Forest
- Gradient Boosting (Best Performing)

---

## Evaluation Metrics

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Gradient Boosting provided the best balance between precision and recall.

---

## Key Learning Outcomes

- Data cleaning and handling missing values
- One-hot encoding for categorical variables
- Train-test splitting with stratification
- Comparing multiple classification models
- Interpreting confusion matrices
- Understanding class imbalance effects
- Model persistence using joblib
- Building a simple command-line prediction demo

---

## Project Structure
```
aiprojectca/
│
├── notebooks/
│ └── AIY2X001157014.ipynb
│
├── demo.py
├── .gitignore
└── README.md
```



---

## How to Run

1. Clone the repository:
```
git clone https://github.com/dannybirin/income-prediction-ml.git
cd income-prediction-ml
```

2. Create and activate a virtual environment:
Windows:
```
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:
```
python3 -m venv venv
source venv/bin/activate
```


3. Install dependencies:
```
pip install pandas numpy scikit-learn matplotlib
```


4. Run the demo:

```
python demo.py
```

## Notes

- Model and large dataset files are excluded via `.gitignore`.
- This project was completed as part of a second-year BSc in Cloud Computing coursework.

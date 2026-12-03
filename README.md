<<<<<<< HEAD
# Cancer Patient Data Analysis and Death-Event Prediction

An educational machine-learning project based on the uploaded `ML_CaseStudy.ipynb`. It performs data cleaning, exploratory data analysis (EDA), and classification using Decision Tree and Random Forest models to predict the `event_death` target.

> **Important:** This is an educational case study, not a medical device. Predictions must not be used for diagnosis, prognosis, or treatment decisions.

## Project structure

```text
cancer-patient-ml-github/
├── data/
│   ├── .gitkeep
│   └── cancer_datasett.csv   # Add your dataset here (not included)
├── models/                   # Trained model files are generated here
├── reports/                  # EDA charts and evaluation reports are generated here
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

- Python 3.10 or newer
- The CSV dataset used in your notebook, with an `event_death` target column

## Run locally

1. Download or clone this repository.
2. Put your dataset in `data/cancer_datasett.csv`.
3. Open a terminal in the project folder.
4. Create and activate a virtual environment (recommended):

   **Windows**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS/Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
6. Run:
   ```bash
   python main.py
   ```

## What the project does

1. Loads the CSV and standardizes column names.
2. Converts blank cells to missing values and removes duplicate rows.
3. Normalizes common categorical columns.
4. Converts expected numeric columns and marks invalid ages as missing.
5. Applies the notebook's mapping of `event_death` values 2 and 3 to 0, then keeps valid target values 0 and 1.
6. Saves missing-value and statistical summaries plus EDA charts.
7. Excludes `patient_id` and `vital_status` from model features to reduce identifier use and target leakage.
8. Imputes missing values, scales numeric features, and one-hot encodes categorical features inside a scikit-learn pipeline.
9. Trains and evaluates Decision Tree and Random Forest classifiers.
10. Saves the model with the highest test-set F1-score.

## Generated files

- `reports/missing_values.csv`
- `reports/summary_statistics.csv`
- `reports/cancer_type_distribution.png` (if `cancer_type` exists)
- `reports/correlation_heatmap.png`
- `reports/model_comparison.csv`
- Confusion-matrix images for both models
- `models/best_model.joblib`
- `models/model_metadata.json`

## Dataset note

The original notebook references `cancer_datasett.csv`, but the dataset was not included with the uploaded notebook. Obtain the dataset from its authorized source and place it in the `data/` folder. Do not upload private or identifiable patient data to a public GitHub repository.

## Push to GitHub

Create an empty repository on GitHub, then run these commands from this project folder:

```bash
git init
git add .
git commit -m "Add cancer patient ML analysis project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your own GitHub repository URL.
=======
# Cancer Dataset Analysis and Outcome Prediction

## Project Overview
This project analyzes a cancer dataset and applies machine learning classification techniques to predict recorded patient outcomes.

## Dataset
- Total Records: 1,056
- Total Attributes: 21
- Target Variable: `event_death`
- Class 0: No death event recorded
- Class 1: Death event recorded

## Algorithms Used
- Random Forest – Primary Algorithm
- Decision Tree – Comparison Algorithm
- XGBoost – Comparison Algorithm

## Methodology
1. Data inspection and preprocessing
2. Missing-value handling
3. Exploratory Data Analysis
4. Feature preparation and selection
5. Train-test splitting
6. Model training
7. Model evaluation
8. Algorithm comparison

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- Weighted F1-score
- Confusion Matrix
- ROC-AUC

## Tools and Technologies
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## Project Outcome
Random Forest was used as the primary classification algorithm and compared with Decision Tree and XGBoost models.
>>>>>>> origin/main

# Student Performance Prediction - Classification Task

This project implements a machine learning classification model to predict whether a student will pass or fail based on various features such as attendance, study time, parental education, and other demographic and behavioral factors.

## Dataset

**Source:** UCI Student Performance Dataset (Mathematics Course)

The dataset is located in the `archive/` directory:
- `student-mat.csv` - Student performance data for Mathematics course
- `student-por.csv` - Student performance data for Portuguese language course (not used in this task)
- `student.txt` - Dataset documentation

**Dataset Link:** [UCI Machine Learning Repository - Student Performance Data Set](https://archive.ics.uci.edu/ml/datasets/Student+Performance)

**Dataset Characteristics:**
- **Samples:** 395 students
- **Features:** 32 attributes (demographics, family background, study habits, lifestyle factors)
- **Target Variable:** Pass/Fail (binary classification based on final grade G3 >= 10)

**Key Features Used:**
- Demographics: school, sex, age, address
- Family: family size, parent education, parent jobs, cohabitation status
- Academic: study time, past failures, extra support
- Lifestyle: alcohol consumption, health, absences, free time, social activities

## Requirements

Install the required packages using:

```bash
pip install -r requirements.txt
```

Or manually install:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

### Option 1: Jupyter Notebook (Recommended)
1. **Install Jupyter if not already installed:**
   ```bash
   pip install jupyter
   ```

2. **Open the notebook:**
   - Open `notebook.ipynb`
   - Run all cells (Cell → Run All) or run cells sequentially

3. **The notebook includes:**
   - Well-documented markdown explanations for each step
   - Interactive code cells
   - Inline visualizations
   - Step-by-step execution

### Python Prediction Function Using Trained models.
1. **Ensure the dataset is in the correct location:**
   - The script expects `saved_models/**` to be in the same directory

2. **Run the Python script:**
   ```bash
   python predict_student.py
   ```

3. **The script will:**
   - Load trained model artifacts.
   - Predict whether a student will pass or fail.
   - Returns dict : Dictionary containing prediction and probabilities.

## Model Used

**Primary Model:** Random Forest Classifier (with hyperparameter tuning)

**Hyperparameters Tuned:**
- `n_estimators`: [50, 100, 200]
- `max_depth`: [5, 10, 20, None]
- `min_samples_split`: [2, 5, 10]
- `min_samples_leaf`: [1, 2, 4]

**Tuning Method:** Grid Search with 5-fold cross-validation


## Output Files

- `model_analysis.png` - Visualization containing:
  - Top 15 feature importances
  - Confusion matrix heatmap
  - Pass/Fail distribution
  - Feature correlations with target

## Project Structure

```
task/
├── archive/
│   ├── student-mat.csv          # Main dataset
│   ├── student-por.csv          # Portuguese course data (not used)
│   ├── student.txt              # Dataset documentation
│   └── student-merge.R          # R script for merging datasets
├── notebook.ipynb  # Jupyter Notebook (recommended)
├── predict_student.py     # Python script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Key Implementation Details

1. **Binary Classification Target:**
   - Pass: G3 (final grade) >= 10
   - Fail: G3 < 10

2. **Feature Engineering:**
   - Excluded G1 and G2 grades from features (to avoid data leakage)
   - Encoded categorical variables using Label Encoding
   - Standardized numerical features for Logistic Regression

3. **Evaluation Metrics:**
   - **Accuracy:** Overall correctness of predictions
   - **F1 Score:** Harmonic mean of precision and recall (handles class imbalance)

4. **Feature Importance:**
   - Random Forest provides feature importance scores
   - Top features typically include: study time, past failures, absences, parental education

## Bonus Features Implemented

**Feature Visualization:** 
   - Feature importance plots
   - Confusion matrix heatmap
   - Distribution plots
   - Correlation analysis

**Hyperparameter Tuning:**
   - Grid Search with cross-validation
   - Optimized for F1 score

## Notes

- The dataset uses semicolon (`;`) as delimiter
- Some students may appear in both math and Portuguese datasets (382 overlapping students)
- The model uses only the Mathematics course dataset for this task
- All visualizations are saved automatically

## Author

Faraimunashe Manjeese - Student Performance Prediction Task


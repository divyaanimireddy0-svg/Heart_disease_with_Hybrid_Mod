# CHD Hybrid Stacking Project

## Dataset
Use the supplied `CHD_preprocessed.csv` file. It has 4,133 rows and 16 columns.
The target column is `TenYearCHD`; the other 15 columns are input features.

## Hybrid method
This project uses a Stacking Classifier:
- Base model 1: Logistic Regression
- Base model 2: Random Forest
- Meta-model: Logistic Regression

The base models are trained on the same training split. Their out-of-fold
probability predictions are used by the meta-model to produce the final class.

## Folder structure
CHD_Hybrid_Stacking_Project/
  dataset/
    CHD_preprocessed.csv
  model.py
  main.py
  app.py
  requirements.txt

## Setup (Windows PowerShell)
1. Open this project folder in VS Code.
2. Open Terminal in VS Code.
3. Install packages:
   `py -m pip install -r requirements.txt`
4. Train and evaluate:
   `py main.py`
5. Start the web app:
   `py -m streamlit run app.py`

If `py` does not work, use `python` instead.

## Important
- Copy the supplied CSV into the `dataset` folder and name it exactly
  `CHD_preprocessed.csv`.
- Run `main.py` before starting Streamlit.
- The paper selected by the student is a broad review paper. It discusses
  machine-learning approaches and research challenges; it does not define
  this exact Logistic Regression + Random Forest stacking architecture.
  This hybrid combination is an implementation choice for this project.
- `TenYearCHD` represents the dataset's 10-year CHD outcome label. The app is
  an academic demonstration, not a medical diagnostic tool.

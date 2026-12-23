# SEM3-WI Student Analysis Dashboard

A Semester 3 Work Integrated (SEM3-WI) project that studies how student habits during online learning relate to stress level, and builds a complete classification pipeline with an interactive dashboard.

## Dataset

`student_mental_health.csv` — 1000 students, 10 columns:

| Column | Type | Use |
|---|---|---|
| `Name` | text | Dropped (no link to stress) |
| `Gender` | Male / Female / Other | Feature |
| `Age` | number (15–26) | Feature |
| `Education Level` | Class 8–12, BA, BSc, BTech, MA, MSc, MTech | Feature |
| `Screen Time (hrs/day)` | number | Feature |
| `Sleep Duration (hrs)` | number | Feature |
| `Physical Activity (hrs/week)` | number | Feature |
| `Anxious Before Exams` | Yes / No | Feature |
| `Academic Performance Change` | Improved / Same / Declined | Feature |
| `Stress Level` | Low / Medium / High | **Target** |

## Method

The target has 3 categories, so this is a **classification** problem.

1. **Load** the CSV with `pandas`.
2. **Clean**: strip spaces, remove duplicates, range checks on numbers, allowed-category checks, drop rows without the target, drop `Name`.
3. **Explore**: distribution charts, boxplots, grouped percentage charts, chi-square tests (text columns) and ANOVA tests (number columns).
4. **Split**: 80/20 stratified train/test split (`random_state=42`).
5. **Preprocess in a `Pipeline`**: `ColumnTransformer` with `StandardScaler` (numbers) and `OneHotEncoder` (text), fitted only on training data (no leakage).
6. **Train and compare**: Dummy baseline, Logistic Regression, Decision Tree, Random Forest. Metrics: accuracy, macro F1, 5-fold stratified cross-validation.
7. **Evaluate and save**: classification report, confusion matrix, Random Forest feature importance, prediction function, model saved to `stress_model.joblib`.

## Results

- 1000 rows, 10 columns. No missing values, duplicates, or out-of-range values.
- Stress levels: Medium 492 (49.2%), Low 327 (32.7%), High 181 (18.1%).
- Statistical tests: every chi-square and ANOVA p-value is above 0.05. No column is statistically related to `Stress Level`.

| Model | Test Accuracy | Test Macro F1 | CV Macro F1 (mean) |
|---|---|---|---|
| Dummy (most frequent) | 0.490 | 0.219 | 0.220 |
| Logistic Regression | 0.475 | 0.281 | 0.269 |
| Decision Tree | 0.380 | 0.367 | 0.340 |
| Random Forest | 0.380 | 0.269 | 0.291 |

**Conclusion:** no real model beats the Dummy baseline. With these columns, `Stress Level` cannot be predicted. A useful model needs a better target (for example a standard stress questionnaire score) and richer features (study hours, exams and marks, sleep quality, family support, internet problems).

## Project structure

| File | Purpose |
|---|---|
| `student_analysis_dashboard.ipynb` | Analysis and machine learning notebook |
| `demo_dashboard.ipynb` | Demo walkthrough: the same 4 pages as the dashboard, run in a notebook |
| `app.py` | Streamlit dashboard (Overview, Explore Data, Model Performance, Predict Stress) |
| `stress_model.joblib` | Saved model pipeline (scaler + one-hot encoder + Decision Tree) |
| `student_mental_health.csv` | Dataset |
| `requirements.txt` | Python packages |
| `run_dashboard.bat` | One-click start on Windows |
| `.streamlit/config.toml` | App theme colors and font |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://127.0.0.1:8501`. On Windows you can also double-click `run_dashboard.bat`.

**Notebooks:** open `student_analysis_dashboard.ipynb` (full analysis and model) or `demo_dashboard.ipynb` (demo walkthrough of the dashboard) in Jupyter or Google Colab and run all cells. In Colab, upload `student_mental_health.csv` first. The analysis notebook writes `stress_model.joblib`.

## Deploy

The app is ready for Streamlit Community Cloud.

1. Create an empty repository on GitHub (no README, no .gitignore).
2. In this folder, run:

```bash
git init
git add .
git commit -m "SEM3-WI student stress analysis dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

3. Go to `https://share.streamlit.io` and select **New app**.
4. Choose the repository, branch `main`, and main file `app.py`.
5. Click **Deploy**.

No secrets or extra settings are needed. The app reads the CSV from the same folder. If `stress_model.joblib` is missing, the app retrains the model on startup.

## Libraries

`pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, `joblib`, `streamlit`.

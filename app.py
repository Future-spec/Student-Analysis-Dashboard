"""
SEM3-WI Student Analysis Dashboard
Run with:  streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy.stats import chi2_contingency, f_oneway
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "student_mental_health.csv"
MODEL_FILE = ROOT / "stress_model.joblib"

ORDER = ["Low", "Medium", "High"]
COLORS = {"Low": "#2E7D32", "Medium": "#F9A825", "High": "#C62828"}
NUMERIC_COLS = [
    "Age",
    "Screen Time (hrs/day)",
    "Sleep Duration (hrs)",
    "Physical Activity (hrs/week)",
]
TEXT_COLS = [
    "Gender",
    "Education Level",
    "Anxious Before Exams",
    "Academic Performance Change",
]

# ---------------------------------------------------------------------------
# Data and model helpers (cached so the app stays fast)
# ---------------------------------------------------------------------------


@st.cache_data
def load_data():
    """Load the CSV and run the same cleaning steps as the notebook."""
    if not DATA_FILE.exists():
        st.error(f"Data file not found next to app.py: {DATA_FILE.name}")
        st.stop()

    df = pd.read_csv(DATA_FILE)

    # 1. Remove extra spaces in text columns
    for col in ["Name", "Gender", "Education Level", "Stress Level",
                "Anxious Before Exams", "Academic Performance Change"]:
        df[col] = df[col].str.strip()

    # 2. Remove duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Number range checks
    limits = {
        "Age": (5, 60),
        "Screen Time (hrs/day)": (0, 24),
        "Sleep Duration (hrs)": (0, 24),
        "Physical Activity (hrs/week)": (0, 168),
    }
    for col, (low, high) in limits.items():
        bad = df[col].notna() & ~df[col].between(low, high)
        df[col] = df[col].mask(bad)

    # 4. Allowed categories
    allowed = {
        "Gender": ["Male", "Female", "Other"],
        "Stress Level": ["Low", "Medium", "High"],
        "Anxious Before Exams": ["Yes", "No"],
        "Academic Performance Change": ["Improved", "Same", "Declined"],
    }
    for col, values in allowed.items():
        bad = df[col].notna() & ~df[col].isin(values)
        df[col] = df[col].mask(bad)

    # 5. Drop rows without the target, 6. drop Name
    df = df.dropna(subset=["Stress Level"]).drop(columns=["Name"])
    return df


@st.cache_resource
def train_and_score():
    """Train the 4 models from the notebook and return scores + fitted objects."""
    df = load_data()
    y = df["Stress Level"]
    X = df.drop(columns=["Stress Level"])
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    def make_model(classifier):
        preprocess = ColumnTransformer(transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ])
        return Pipeline(steps=[("preprocess", preprocess), ("model", classifier)])

    models = {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted = {}
    reports = {}
    matrices = {}

    for name, classifier in models.items():
        pipeline = make_model(classifier)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        cv_scores = cross_val_score(make_model(classifier), X, y, cv=cv, scoring="f1_macro")

        fitted[name] = pipeline
        reports[name] = classification_report(y_test, predictions, digits=3, zero_division=0)
        matrices[name] = confusion_matrix(y_test, predictions, labels=ORDER)
        rows.append({
            "Model": name,
            "Test Accuracy": round(accuracy_score(y_test, predictions), 3),
            "Test Macro F1": round(f1_score(y_test, predictions, average="macro"), 3),
            "CV Macro F1 (mean)": round(cv_scores.mean(), 3),
            "CV Macro F1 (std)": round(cv_scores.std(), 3),
        })

    results = pd.DataFrame(rows).set_index("Model")
    non_dummy = results.drop(index="Dummy (most frequent)")
    best_name = non_dummy["CV Macro F1 (mean)"].idxmax()

    rf_pipeline = fitted["Random Forest"]
    feature_names = rf_pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pd.Series(
        rf_pipeline.named_steps["model"].feature_importances_, index=feature_names
    ).sort_values()

    return {
        "results": results,
        "fitted": fitted,
        "reports": reports,
        "matrices": matrices,
        "best_name": best_name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "importances": importances,
    }


@st.cache_resource
def load_model():
    """Load the model saved by the notebook. Retrain if the file is missing."""
    if MODEL_FILE.exists():
        try:
            return joblib.load(MODEL_FILE), "stress_model.joblib"
        except Exception:
            pass  # Saved file is broken or made by another library version
    info = train_and_score()
    return info["fitted"][info["best_name"]], f"{info['best_name']} (retrained)"


@st.cache_data
def statistical_tests():
    """Chi-square for text columns, ANOVA for number columns."""
    df = load_data()
    rows = []
    for col in TEXT_COLS:
        table = pd.crosstab(df[col], df["Stress Level"])
        chi2, p, dof, _ = chi2_contingency(table)
        rows.append({
            "Column": col, "Test": "Chi-square", "Statistic": round(chi2, 2),
            "p-value": round(p, 3),
            "Verdict": "Related" if p < 0.05 else "Not related",
        })
    for col in NUMERIC_COLS:
        groups = [df.loc[df["Stress Level"] == lvl, col] for lvl in ORDER]
        f_stat, p = f_oneway(*groups)
        rows.append({
            "Column": col, "Test": "One-way ANOVA", "Statistic": round(f_stat, 3),
            "p-value": round(p, 3),
            "Verdict": "Means differ" if p < 0.05 else "No difference",
        })
    return pd.DataFrame(rows)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_overview(df):
    st.title("Student Mental Health Analysis")
    st.caption("How screen time, sleep, physical activity and other habits relate to "
               "stress during online learning.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{len(df):,}")
    c2.metric("Avg screen time", f"{df['Screen Time (hrs/day)'].mean():.1f} h/day")
    c3.metric("Avg sleep", f"{df['Sleep Duration (hrs)'].mean():.1f} h")
    c4.metric("Avg activity", f"{df['Physical Activity (hrs/week)'].mean():.1f} h/week")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Stress level distribution")
        counts = df["Stress Level"].value_counts().reindex(ORDER)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(counts.index, counts.values, width=0.55,
                      color=[COLORS[k] for k in counts.index])
        for bar, value in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 6,
                    f"{value} ({value / len(df) * 100:.1f}%)", ha="center", fontsize=9)
        ax.set_ylim(0, counts.max() * 1.18)
        ax.set_ylabel("Number of students")
        _style(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Key findings")
        st.markdown(
            "- **Medium** is the largest group (49.2%). The classes are imbalanced.\n"
            "- All **chi-square** and **ANOVA** tests give **p > 0.05**. No column is "
            "statistically related to Stress Level.\n"
            "- **Model result:** no model beats the Dummy baseline. See **Model "
            "Performance** for the scores."
        )


def page_explore(df):
    st.title("Explore the data")
    st.caption(f"{len(df):,} cleaned rows · {len(df.columns)} columns used for analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Stress levels", "Habits by stress", "Text columns", "Statistical tests", "Clean data"]
    )

    with tab1:
        counts = df["Stress Level"].value_counts().reindex(ORDER)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        bars = ax.bar(counts.index, counts.values, width=0.55,
                      color=[COLORS[k] for k in counts.index])
        for bar, value in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 6,
                    f"{value} ({value / len(df) * 100:.1f}%)", ha="center", fontsize=9)
        ax.set_ylim(0, counts.max() * 1.18)
        ax.set_title("Number of students in each stress level")
        ax.set_ylabel("Number of students")
        _style(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(pd.DataFrame({
            "Students": counts.values,
            "Percent": (counts.values / len(df) * 100).round(1),
        }, index=counts.index))

    with tab2:
        col = st.selectbox("Choose a number column", NUMERIC_COLS, key="box_col")
        fig, ax = plt.subplots(figsize=(7.5, 4))
        groups = [df.loc[df["Stress Level"] == lvl, col] for lvl in ORDER]
        bp = ax.boxplot(groups, tick_labels=ORDER, patch_artist=True,
                        medianprops=dict(color="#0D47A1", linewidth=1.5))
        for patch, lvl in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COLORS[lvl])
            patch.set_alpha(0.65)
        ax.set_title(f"{col} by stress level")
        ax.set_xlabel("Stress level")
        _style(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("**Average value per stress level**")
        st.dataframe(df.groupby("Stress Level")[NUMERIC_COLS].mean().round(2).reindex(ORDER))
        st.caption("Averages are almost equal in all three groups.")

    with tab3:
        col = st.selectbox("Choose a text column", TEXT_COLS, key="bar_col")
        pct = (pd.crosstab(df[col], df["Stress Level"], normalize="index")[ORDER] * 100).round(1)
        fig, ax = plt.subplots(figsize=(8, 4.2))
        pct.plot(kind="bar", ax=ax, edgecolor="white",
                 color=[COLORS[k] for k in ORDER])
        ax.set_title(f"Stress level % by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Percent of students in the group")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(title="Stress", fontsize=8)
        _style(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("**Counts**")
        st.dataframe(pd.crosstab(df[col], df["Stress Level"])[ORDER])

    with tab4:
        st.markdown("A p-value below **0.05** means the column is related to stress "
                    "(or the group means differ).")
        st.dataframe(statistical_tests())
        st.warning("Every p-value is above 0.05. No column is related to Stress Level "
                   "in this dataset.")

    with tab5:
        st.dataframe(df)
        st.download_button(
            "Download cleaned data as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_student_mental_health.csv",
            mime="text/csv",
        )


def page_model():
    st.title("Model performance")
    info = train_and_score()
    results = info["results"]

    st.warning("**Result:** no model beats the Dummy baseline. With these columns, "
               "Stress Level cannot be predicted.")

    st.subheader("Model comparison")
    st.caption(f"Train rows: {info['train_rows']} · Test rows: {info['test_rows']} · "
               "5-fold stratified cross-validation")
    st.dataframe(results)

    plot_df = results[["Test Accuracy", "Test Macro F1", "CV Macro F1 (mean)"]]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    plot_df.plot(kind="bar", ax=ax, ylim=(0, 1.08), rot=0, edgecolor="white",
                 color=["#1976D2", "#FB8C00", "#43A047"])
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    ax.set_title("Model comparison (higher is better; Dummy is the baseline)")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right", fontsize=8)
    _style(ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "- **Dummy (most frequent)** always predicts Medium. It is the baseline to beat.\n"
        "- **Accuracy** = correct predictions / total predictions.\n"
        "- **Macro F1** = F1 averaged over the 3 classes with equal weight.\n"
        "- **CV Macro F1** = macro F1 on 5 different train/validation splits; the mean "
        "is more stable than one split."
    )

    st.divider()
    st.subheader("Model details")
    chosen = st.selectbox("Choose a model", list(results.index),
                          index=list(results.index).index(info["best_name"]),
                          key="model_choice")

    col_report, col_matrix = st.columns([1.05, 1])
    with col_report:
        st.markdown(f"**Classification report — {chosen}**")
        st.code(info["reports"][chosen], language="text")
    with col_matrix:
        fig, ax = plt.subplots(figsize=(4.8, 4))
        ConfusionMatrixDisplay(info["matrices"][chosen], display_labels=ORDER).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set_title(f"Confusion matrix — {chosen}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.caption("Rows = actual class, columns = predicted class. Correct answers are on "
               "the diagonal.")

    st.divider()
    st.subheader("Random Forest — feature importance")
    importances = info["importances"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    importances.tail(12).plot(kind="barh", ax=ax, color="#1976D2")
    ax.set_title("Top feature importances")
    ax.set_xlabel("Importance")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    top = importances.sort_values(ascending=False).head(5).round(3)
    st.dataframe(pd.DataFrame({"Importance": top.values}, index=top.index))
    st.caption("Importance is spread over the number columns and is tiny for the text "
               "columns. No column is a clear driver of stress.")


def page_predict():
    st.title("Predict stress level")
    st.warning("This model does not beat the baseline. The prediction is for "
               "demonstration only and is not advice about a student's stress.")

    model, model_source = load_model()

    with st.form("predict_form"):
        st.markdown("**Student details**")
        c1, c2 = st.columns(2)
        gender = c1.selectbox("Gender", ["Male", "Female", "Other"])
        age = c2.slider("Age", 15, 26, 20)
        education = c1.selectbox("Education Level", [
            "Class 8", "Class 9", "Class 10", "Class 11", "Class 12",
            "BA", "BSc", "BTech", "MA", "MSc", "MTech",
        ])
        screen = c2.slider("Screen time (hrs/day)", 2.0, 12.0, 7.0, 0.1)
        sleep = c1.slider("Sleep duration (hrs)", 4.0, 9.0, 6.5, 0.1)
        activity = c2.slider("Physical activity (hrs/week)", 0.0, 10.0, 5.0, 0.1)
        anxious = c1.radio("Anxious before exams", ["No", "Yes"], horizontal=True)
        performance = c2.radio("Academic performance change",
                               ["Improved", "Same", "Declined"], horizontal=True)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        student = pd.DataFrame([{
            "Gender": gender,
            "Age": age,
            "Education Level": education,
            "Screen Time (hrs/day)": screen,
            "Sleep Duration (hrs)": sleep,
            "Physical Activity (hrs/week)": activity,
            "Anxious Before Exams": anxious,
            "Academic Performance Change": performance,
        }])
        predicted = model.predict(student)[0]
        probabilities = {}
        if hasattr(model, "predict_proba"):
            probabilities = dict(zip(model.classes_, model.predict_proba(student)[0]))

        st.subheader("Result")
        r1, r2 = st.columns([1, 1.6])
        with r1:
            st.metric("Predicted stress level", predicted)
            st.caption(f"Model: {model_source}")
        with r2:
            if probabilities:
                values = [probabilities.get(k, 0.0) for k in ORDER]
                fig, ax = plt.subplots(figsize=(4.8, 2.6))
                ax.bar(ORDER, values, width=0.55, color=[COLORS[k] for k in ORDER])
                for i, value in enumerate(values):
                    ax.text(i, value + 0.03, f"{value:.0%}", ha="center", fontsize=9)
                ax.set_ylim(0, 1.1)
                ax.set_ylabel("Probability")
                _style(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    st.divider()
    st.caption("Dataset shares: Medium 49.2%, Low 32.7%, High 18.1%. A model with real "
               "skill must beat these numbers on a test set.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    st.set_page_config(
        page_title="Student Analysis Dashboard",
        page_icon="🎓",
        layout="wide",
    )

    df = load_data()

    st.sidebar.title("🎓 Student Analysis")
    st.sidebar.caption("SEM3-WI project · Online learning and stress")
    page = st.sidebar.radio(
        "Go to",
        ["Overview", "Explore Data", "Model Performance", "Predict Stress"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.info(
        "No column is statistically related to Stress Level, and no model beats "
        "the Dummy baseline."
    )

    if page == "Overview":
        page_overview(df)
    elif page == "Explore Data":
        page_explore(df)
    elif page == "Model Performance":
        page_model()
    elif page == "Predict Stress":
        page_predict()


if __name__ == "__main__":
    main()

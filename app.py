
import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

st.set_page_config(
    page_title="CHD Prediction Dashboard",
    page_icon="❤️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #F3F6FC;
    color: #172B4D;
}

.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #142D4E !important;
    font-weight: 700 !important;
}

p, label {
    color: #263B55 !important;
}

[data-testid="stMetric"] {
    background: white !important;
    padding: 8px 10px !important;
    border-radius: 10px;
    border: 1px solid #D6E2F0;
    min-height: 78px;
}

[data-testid="stMetricLabel"] {
    color: #425B76 !important;
    font-size: 12px !important;
}

[data-testid="stMetricValue"] {
    color: #1261A0 !important;
    font-size: 21px !important;
}

[data-testid="stSidebar"] {
    background-color: #142D4E !important;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.stSelectbox label, .stNumberInput label {
    color: #172B4D !important;
    font-weight: 600 !important;
}

.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    background-color: white !important;
    color: #172B4D !important;
}

.stButton > button {
    background-color: #1261A0 !important;
    color: white !important;
    border-radius: 9px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #0B477A !important;
}

[data-testid="stDataFrame"] {
    background: white;
}

</style>
""", unsafe_allow_html=True)

MODEL_PATH = "chd_hybrid_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. First run: python main.py")
    st.stop()

saved = joblib.load(MODEL_PATH)

model = saved["model"]
feature_names = saved["feature_names"]
metrics = saved["metrics"]

st.title("❤️ Coronary Heart Disease Prediction")
st.caption("Hybrid Machine Learning | Logistic Regression + Random Forest Stacking")

st.warning(
    "Educational project only. This model is not a medical diagnosis."
)

st.sidebar.title("❤️ CHD Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Patient Prediction", "Model Analytics"]
)

if page == "Dashboard":

    st.header("Model Performance")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    c2.metric("Precision", f"{metrics['precision']*100:.2f}%")
    c3.metric("Recall", f"{metrics['recall']*100:.2f}%")
    c4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")

    c5.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']*100:.2f}%"
        if metrics.get("roc_auc") is not None else "N/A"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Performance Graph")

        names = ["Accuracy", "Precision", "Recall", "F1"]
        scores = [
            metrics["accuracy"] * 100,
            metrics["precision"] * 100,
            metrics["recall"] * 100,
            metrics["f1"] * 100
        ]

        fig, ax = plt.subplots(figsize=(4, 2.5))

        bars = ax.bar(
            names,
            scores,
            color=["#1769AA", "#22A699", "#E6A23C", "#8064A2"],
            width=0.5
        )

        ax.set_ylim(0, 100)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=7)
        ax.set_ylabel("Score (%)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.2)

        plt.tight_layout()
        st.pyplot(fig, width=400)
        plt.close(fig)

    with right:
        st.subheader("CHD Distribution")

        counts = pd.Series(saved["y_test"]).value_counts().reindex(
            [0, 1], fill_value=0
        )

        fig, ax = plt.subplots(figsize=(4, 2.5))

        ax.pie(
            counts.values,
            labels=["No CHD", "CHD"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 8},
            colors=["#22A699", "#E45B68"],
            radius=0.85
        )

        ax.set_title("Test Dataset", fontsize=10)

        st.pyplot(fig, width=400)
        plt.close(fig)

    st.divider()

    st.subheader("Confusion Matrix")

    cm = saved["confusion_matrix"]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No CHD", "CHD"],
        yticklabels=["No CHD", "CHD"],
        annot_kws={"size": 9},
        cbar=False,
        ax=ax
    )

    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)
    ax.tick_params(labelsize=8)

    plt.tight_layout()
    st.pyplot(fig, width=350)
    plt.close(fig)


elif page == "Patient Prediction":

    st.header("Patient Health Information")
    st.write("Enter patient values according to your dataset.")

    fields = [
        ("male", "Male (1) / Female (0)", 0, 1, 1, 1),
        ("age", "Age (years)", 18, 100, 45, 1),
        ("education", "Education category", 0, 4, 1, 1),
        ("currentSmoker", "Current smoker", 0, 1, 0, 1),
        ("cigsPerDay", "Cigarettes per day", 0, 100, 0, 1),
        ("BPMeds", "Blood pressure medication", 0, 1, 0, 1),
        ("prevalentStroke", "Previous stroke", 0, 1, 0, 1),
        ("prevalentHyp", "Hypertension", 0, 1, 0, 1),
        ("diabetes", "Diabetes", 0, 1, 0, 1),
        ("totChol", "Total cholesterol", 80, 700, 200, 1),
        ("sysBP", "Systolic blood pressure", 60, 300, 120, 1),
        ("diaBP", "Diastolic blood pressure", 30, 200, 80, 1),
        ("BMI", "BMI", 10, 80, 25.0, 0.1),
        ("heartRate", "Heart rate", 30, 220, 75, 1),
        ("glucose", "Glucose", 30, 500, 85, 1)
    ]

    values = {}

    left, right = st.columns(2)

    for i, (key, label, minv, maxv, default, step) in enumerate(fields):

        if key not in feature_names:
            continue

        with (left if i % 2 == 0 else right):

            if key in [
                "male", "currentSmoker", "BPMeds",
                "prevalentStroke", "prevalentHyp", "diabetes"
            ]:

                values[key] = st.selectbox(
                    label,
                    [0, 1],
                    index=int(default),
                    key=key
                )

            else:

                values[key] = st.number_input(
                    label,
                    min_value=float(minv),
                    max_value=float(maxv),
                    value=float(default),
                    step=float(step),
                    key=key
                )

    missing = [name for name in feature_names if name not in values]

    if missing:
        st.error("Missing input fields: " + ", ".join(missing))

    elif st.button("Predict Heart Disease Risk", use_container_width=True):

        input_df = pd.DataFrame(
            [[values[col] for col in feature_names]],
            columns=feature_names
        )

        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Higher predicted CHD risk class")
        else:
            st.success("Lower predicted CHD risk class")

        st.metric(
            "Model Class 1 Probability",
            f"{probability*100:.2f}%"
        )

        fig, ax = plt.subplots(figsize=(3.5, 2.8))

        ax.pie(
            [probability, 1-probability],
            labels=["Class 1", "Class 0"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 8},
            colors=["#E45B68", "#22A699"],
            radius=0.85
        )

        ax.set_title("Prediction Probability", fontsize=10)

        st.pyplot(fig, width=350)
        plt.close(fig)

        st.caption(
            "Model probability is not a confirmed individual medical risk."
        )


elif page == "Model Analytics":

    st.header("Model Analytics")

    y_test = saved["y_test"]
    probabilities = saved["probabilities"]
    predictions = saved["predictions"]

    st.subheader("ROC Curve")

    if len(set(y_test)) == 2:

        fpr, tpr, thresholds = roc_curve(y_test, probabilities)
        roc_value = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(4, 3))

        ax.plot(
            fpr,
            tpr,
            label=f"AUC = {roc_value:.3f}",
            color="#1769AA",
            linewidth=2
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray"
        )

        ax.set_xlabel("False Positive Rate", fontsize=8)
        ax.set_ylabel("True Positive Rate", fontsize=8)
        ax.set_title("ROC Curve", fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)

        plt.tight_layout()
        st.pyplot(fig, width=400)
        plt.close(fig)

    else:
        st.info("ROC curve requires both classes.")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Prediction Distribution")

        predicted_counts = pd.Series(predictions).value_counts().reindex(
            [0, 1], fill_value=0
        )

        fig, ax = plt.subplots(figsize=(4, 2.5))

        ax.pie(
            predicted_counts.values,
            labels=["No CHD", "CHD"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 8},
            colors=["#22A699", "#E45B68"],
            radius=0.85
        )

        st.pyplot(fig, width=400)
        plt.close(fig)

    with right:

        st.subheader("Feature Importance")

        try:

            rf_pipeline = model.named_estimators_["random_forest"]
            rf_classifier = rf_pipeline.named_steps["classifier"]

            importance = pd.DataFrame({
                "Feature": feature_names,
                "Importance": rf_classifier.feature_importances_
            }).sort_values("Importance", ascending=True)

            fig, ax = plt.subplots(figsize=(4, 3))

            ax.barh(
                importance["Feature"],
                importance["Importance"],
                color="#1769AA"
            )

            ax.tick_params(labelsize=7)
            ax.set_xlabel("Importance", fontsize=8)
            ax.set_title("Feature Importance", fontsize=10)

            plt.tight_layout()
            st.pyplot(fig, width=400)
            plt.close(fig)

        except (AttributeError, KeyError, ValueError):
            st.info("Feature importance not available.")

    st.divider()

    st.subheader("Test Set Prediction Details")

    result_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions,
        "Class 1 Probability": probabilities
    })

    st.dataframe(result_df, use_container_width=True)

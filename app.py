
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "data" / "cleaned_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"

FEATURES = [
    "attendance",
    "study_hours",
    "assignment_score",
    "quiz_score",
    "mock_test_score",
    "average_internal_score"
]


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ATRAS Student Performance System",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# 3. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# ==========================================
# 4. LOAD TRAINED ML MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# ==========================================
# 5. LOAD PROJECT DATA
# ==========================================

try:

    df = load_data()
    model = load_model()

except Exception as error:

    st.error(f"Project loading error: {error}")

    st.info(
        "Run your data preprocessing and model training "
        "scripts before starting Streamlit."
    )

    st.stop()


# ==========================================
# 6. VALIDATE DATASET
# ==========================================

required_columns = FEATURES + ["exam_readiness"]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Missing columns in cleaned_data.csv: {missing_columns}"
    )

    st.stop()


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎓 ATRAS SYSTEM")

st.sidebar.write(
    "Student Performance Prediction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Student Analysis",
        "Readiness Prediction",
        "Syllabus RAG Assistant"
    ]
)


# ==========================================
# 8. MAIN DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title(
        "🎓 ATRAS Student Performance Dashboard"
    )

    st.write(
        "Analyze student learning activities "
        "and predict examination readiness."
    )

    st.divider()

    total_students = len(df)

    ready_students = (
        df["exam_readiness"] == "Ready"
    ).sum()

    not_ready_students = (
        df["exam_readiness"] == "Not Ready"
    ).sum()

    ready_percentage = (
        ready_students / total_students * 100
        if total_students > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        total_students
    )

    col2.metric(
        "Ready Students",
        ready_students
    )

    col3.metric(
        "Not Ready Students",
        not_ready_students
    )

    col4.metric(
        "Readiness Rate",
        f"{ready_percentage:.2f}%"
    )

    st.divider()

    # Readiness distribution

    st.subheader("Examination Readiness Distribution")

    readiness_counts = (
        df["exam_readiness"]
        .value_counts()
        .reset_index()
    )

    readiness_counts.columns = [
        "Readiness",
        "Students"
    ]

    fig1 = px.pie(
        readiness_counts,
        names="Readiness",
        values="Students",
        title="Ready vs Not Ready Students",
        hole=0.4
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # Attendance analysis

    st.subheader("Attendance Analysis")

    fig2 = px.histogram(
        df,
        x="attendance",
        nbins=20,
        title="Student Attendance Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # Study hours analysis

    st.subheader("Study Hours Analysis")

    fig3 = px.histogram(
        df,
        x="study_hours",
        nbins=20,
        title="Student Study Hours Distribution"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # Average scores

    st.subheader("Average Student Scores")

    score_columns = [
        "assignment_score",
        "quiz_score",
        "mock_test_score"
    ]

    score_data = pd.DataFrame({
        "Assessment": score_columns,
        "Average Score": [
            df[column].mean()
            for column in score_columns
        ]
    })

    fig4 = px.bar(
        score_data,
        x="Assessment",
        y="Average Score",
        title="Average Assessment Scores"
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )


# ==========================================
# 9. STUDENT ANALYSIS
# ==========================================

elif page == "Student Analysis":

    st.title("📊 Student Performance Analysis")

    st.write(
        "Explore student learning activities "
        "and academic performance."
    )

    # Display dataset

    st.subheader("Student Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    # Statistics

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    # Attendance vs readiness

    st.subheader("Attendance vs Examination Readiness")

    fig = px.box(
        df,
        x="exam_readiness",
        y="attendance",
        color="exam_readiness",
        title="Attendance by Readiness Category"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Study hours vs readiness

    st.subheader("Study Hours vs Examination Readiness")

    fig = px.box(
        df,
        x="exam_readiness",
        y="study_hours",
        color="exam_readiness",
        title="Study Hours by Readiness Category"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Correlation

    st.subheader("Feature Correlation")

    numeric_df = df.select_dtypes(
        include=["number"]
    )

    correlation = numeric_df.corr()

    fig = px.imshow(
        correlation,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 10. STUDENT READINESS PREDICTION
# ==========================================

elif page == "Readiness Prediction":

    st.title("🤖 Student Examination Readiness Prediction")

    st.write(
        "Enter student ID and learning details "
        "to predict examination readiness."
    )

    st.divider()

    # Student ID input

    st.subheader("Student Information")

    student_id = st.text_input(
        "Enter Student ID",
        placeholder="Example: STU1001"
    )

    st.divider()

    # Student input details

    st.subheader("Student Learning Details")

    col1, col2 = st.columns(2)

    with col1:

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        study_hours = st.number_input(
            "Daily Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=3.0
        )

        assignment_score = st.number_input(
            "Assignment Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

    with col2:

        quiz_score = st.number_input(
            "Quiz Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

        mock_test_score = st.number_input(
            "Mock Test Score",
            min_value=0.0,
            max_value=100.0,
            value=65.0
        )

    # Calculate average internal score

    average_internal_score = (
        assignment_score +
        quiz_score +
        mock_test_score
    ) / 3

    st.metric(
        "Average Internal Score",
        f"{average_internal_score:.2f}"
    )

    st.divider()

    # Prediction button

    if st.button(
        "Predict Examination Readiness",
        type="primary"
    ):

        if not student_id.strip():

            st.warning(
                "Please enter Student ID before prediction."
            )

        else:

            input_data = pd.DataFrame(
                [[
                    attendance,
                    study_hours,
                    assignment_score,
                    quiz_score,
                    mock_test_score,
                    average_internal_score
                ]],
                columns=FEATURES
            )

            try:

                # Predict readiness

                prediction = model.predict(input_data)[0]

                st.divider()

                st.subheader("Prediction Result")

                # Display entered Student ID

                st.write(
                    f"**Student ID:** {student_id.strip()}"
                )

                if prediction == "Ready":

                    st.success(
                        "Student is Ready for Examination"
                    )

                else:

                    st.warning(
                        "Student is Not Ready for Examination"
                    )

                # Prediction probability

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        input_data
                    )[0]

                    classes = model.classes_

                    probability_df = pd.DataFrame({
                        "Readiness": classes,
                        "Probability (%)": probabilities * 100
                    })

                    st.subheader("Prediction Confidence")

                    # Display probabilities

                    prob_col1, prob_col2 = st.columns(2)

                    for _, row in probability_df.iterrows():

                        if row["Readiness"] == "Not Ready":

                            prob_col1.metric(
                                "Not Ready",
                                f"{row['Probability (%)']:.2f}%"
                            )

                        elif row["Readiness"] == "Ready":

                            prob_col2.metric(
                                "Ready",
                                f"{row['Probability (%)']:.2f}%"
                            )

                    # Probability chart

                    fig = px.bar(
                        probability_df,
                        x="Readiness",
                        y="Probability (%)",
                        color="Readiness",
                        title="Examination Readiness Probability",
                        text_auto=".2f"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                st.info(
                    "Note: This prediction is an estimate "
                    "based on the trained machine learning model. "
                    "It is not a guarantee of examination results."
                )

            except Exception as error:

                st.error(
                    f"Prediction error: {error}"
                )


# ==========================================
# 11. RAG SYLLABUS QUESTION ANSWERING
# ==========================================

elif page == "Syllabus RAG Assistant":

    st.title("📚 Syllabus RAG Assistant")

    st.write(
        "Ask questions about your syllabus PDF. "
        "The RAG system retrieves relevant content "
        "and generates answers using Gemini."
    )

    st.divider()

    question = st.text_input(
        "Ask a question about your syllabus:",
        placeholder="Example: What topics are covered in Machine Learning?"
    )

    if st.button(
        "Get Syllabus Answer",
        type="primary"
    ):

        if question.strip():

            try:

                with st.spinner(
                    "Searching syllabus and generating answer..."
                ):

                    from rag.rag_system import ask_syllabus_question

                    result = ask_syllabus_question(question)

                st.subheader("Answer")

                st.write(
                    result["answer"]
                )

                st.subheader("Source Pages")

                if result["source_pages"]:

                    st.write(
                        ", ".join(
                            str(page)
                            for page in result["source_pages"]
                        )
                    )

                else:

                    st.info("No source pages available.")

            except Exception as error:

                st.error(
                    f"RAG system error: {error}"
                )

        else:

            st.warning(
                "Please enter a syllabus question."
            )


# ==========================================
# 12. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "ATRAS Student Performance Prediction System"
)

st.sidebar.caption(
    "Python | Machine Learning | Streamlit | RAG"
)

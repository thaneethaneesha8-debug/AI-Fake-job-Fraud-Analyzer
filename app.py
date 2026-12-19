import os
import re

import joblib
import streamlit as st

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Job Fraud Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- LOAD MODEL ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
    st.error("Model files not found! Please train the model first and place "
             "fraud_model.pkl and tfidf_vectorizer.pkl in the 'models' folder.")
    st.stop()


@st.cache_resource
def load_artifacts():
    return joblib.load(model_path), joblib.load(vectorizer_path)


model, vectorizer = load_artifacts()

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #f3f0ff, #e6f3ff);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #302b8f, #5140dc, #8039ed);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Main headings */
h1, h2, h3 {
    color: #302b70 !important;
    font-weight: 800 !important;
}

/* Labels */
label {
    color: #29245e !important;
    font-weight: 700 !important;
}

/* Input boxes */
.stTextInput input,
.stTextArea textarea {
    background-color: white !important;
    color: #252545 !important;
    border: 2px solid #b9b8ed !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #77778a !important;
}

/* Buttons */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #5140ed, #8b35ec) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 15px !important;
    font-size: 17px !important;
    font-weight: bold !important;
    width: 100%;
}

.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(90deg, #3726c9, #7025d1) !important;
    transform: scale(1.01);
}

/* Form container */
[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border-radius: 20px;
    border: 1px solid #d6d5f2;
    box-shadow: 0 5px 20px rgba(70, 60, 150, 0.10);
}

/* Custom components */
.main-title {
    background: linear-gradient(90deg, #302b8f, #8039ed);
    padding: 28px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.main-title h1,
.main-title p {
    color: white !important;
    margin: 0;
}

.main-title p {
    margin-top: 8px;
    font-size: 16px;
}

.section-title {
    color: #302b70;
    font-size: 24px;
    font-weight: 800;
    margin: 10px 0 15px 0;
}

.info-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #d6d5f2;
    box-shadow: 0 4px 15px rgba(70, 60, 150, 0.08);
    margin-bottom: 15px;
}

.info-card h3 {
    margin-top: 0;
}

.info-card p {
    color: #3d3d5c;
    margin-bottom: 0;
}

.footer {
    text-align: center;
    margin-top: 40px;
    padding: 25px;
    border-radius: 16px;
    background: linear-gradient(90deg, #302b8f, #8039ed);
}

.footer h3,
.footer p {
    color: white !important;
    margin: 4px 0;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HELPERS ----------------


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_fraud_probability(vector):
    """Return the estimated probability of the fraud class (label 1), or None."""
    if not hasattr(model, "predict_proba"):
        return None
    classes = list(model.classes_)
    if 1 not in classes:
        return None
    return float(model.predict_proba(vector)[0][classes.index(1)])


def page_header(title: str, subtitle: str):
    st.markdown(f"""
    <div class="main-title">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🔍 AI FRAUD ANALYZER")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    ["🏠 Home", "📊 About Project", "⚙️ How It Works"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛡️ Project Features")
st.sidebar.markdown("""
- AI Fraud Detection
- NLP Text Analysis
- TF-IDF Vectorization
- Machine Learning
- Risk Assessment
""")

st.sidebar.markdown("---")
st.sidebar.caption("AI Job Fraud Analyzer | 2026")

# ---------------- HOME PAGE ----------------

if page == "🏠 Home":

    page_header(
        "🔍 AI-Powered Fake Job & Recruitment Fraud Analyzer",
        "Smart Recruitment Protection Using Artificial Intelligence & Machine Learning",
    )

    st.markdown('<p class="section-title">✨ Welcome to Smart Job Analysis</p>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🤖 AI Detection</h3>
            <p>Machine learning analyzes job advertisements.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>🔐 Fraud Analysis</h3>
            <p>Identifies patterns associated with suspicious postings.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>📈 Risk Assessment</h3>
            <p>Displays the model's estimated fraud probability.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown('<p class="section-title">📝 Enter Job Advertisement Details</p>',
                unsafe_allow_html=True)

    with st.form("job_analysis_form"):

        col1, col2 = st.columns(2)

        with col1:
            job_title = st.text_input(
                "💼 Job Title",
                placeholder="Example: Software Developer",
            )

        with col2:
            company = st.text_input(
                "🏢 Company Name",
                placeholder="Enter company name",
            )

        job_description = st.text_area(
            "📄 Job Description",
            height=180,
            placeholder="Paste the complete job advertisement here...",
        )

        requirements = st.text_area(
            "📌 Job Requirements",
            height=120,
            placeholder="Enter required qualifications and skills...",
        )

        submitted = st.form_submit_button(
            "🔍 ANALYZE JOB ADVERTISEMENT",
            use_container_width=True,
        )

    # ---------------- PREDICTION ----------------

    if submitted:

        if not job_description.strip():
            st.warning("⚠️ Please enter a job description.")

        else:
            text = clean_text(
                f"{job_title} {company} {job_description} {requirements}"
            )

            vector = vectorizer.transform([text])
            prediction = int(model.predict(vector)[0])
            fraud_probability = get_fraud_probability(vector)

            st.divider()

            st.markdown("""
            <div style="
                background: linear-gradient(90deg,#302b8f,#8039ed);
                padding:20px;
                border-radius:15px;
                color:white;
                margin-bottom:20px;">
                <h2 style="color:white !important;margin:0;">
                    📊 Job Analysis Results
                </h2>
                <p style="color:white;margin:5px 0 0 0;">
                    AI-powered recruitment fraud assessment
                </p>
            </div>
            """, unsafe_allow_html=True)

            res_col1, res_col2 = st.columns(2)

            with res_col1:
                if fraud_probability is not None:
                    st.metric("🚨 Estimated Fraud Risk",
                              f"{fraud_probability * 100:.2f}%")
                else:
                    st.metric("🚨 Estimated Fraud Risk", "N/A")

            with res_col2:
                st.metric(
                    "🤖 AI Classification",
                    "Potentially Fake" if prediction == 1 else "Genuine Pattern",
                )

            if fraud_probability is not None:
                st.progress(min(max(fraud_probability, 0.0), 1.0))

            if prediction == 1:
                st.markdown("""
                <div style="
                    background:#fff0f0;
                    border-left:7px solid #e53935;
                    padding:22px;
                    border-radius:12px;
                    margin-top:20px;">
                    <h2 style="color:#c62828 !important;">
                        🚨 Potentially Fake Job Advertisement
                    </h2>
                    <p style="color:#6d2525;">
                        Our AI model identified patterns associated
                        with potentially fraudulent job advertisements.
                    </p>
                    <b style="color:#c62828;">
                        Please verify the employer before proceeding.
                    </b>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="
                    background:#e9f9ef;
                    border-left:7px solid #20a45a;
                    padding:22px;
                    border-radius:12px;
                    margin-top:20px;">
                    <h2 style="color:#16753d !important;">
                        ✅ Genuine-Looking Job Advertisement
                    </h2>
                    <p style="color:#225c38;">
                        The AI model did not identify strong fraud
                        patterns in this advertisement.
                    </p>
                    <b style="color:#16753d;">
                        Always independently verify the employer.
                    </b>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### 🔍 Analysis Summary")

            s1, s2 = st.columns(2)
            with s1:
                st.info("📝 Job advertisement text analyzed")
            with s2:
                st.info("🤖 Machine learning classification completed")

            st.warning(
                "⚠️ This is an AI-based screening result, not proof "
                "that a job is genuine or fraudulent. Verify the employer "
                "and never pay recruitment fees."
            )

elif page == "📊 About Project":

    page_header(
        "📊 About Our Project",
        "Understanding the AI-Based Recruitment Fraud Detection System",
    )

    st.markdown("### 🎯 Project Objective")
    st.write(
        "The AI-Powered Fake Job & Recruitment Fraud Analyzer is a machine "
        "learning application designed to analyze online job advertisements "
        "and identify patterns associated with fraudulent recruitment."
    )

    st.markdown("### 🚀 Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🐍 Python</h3>
            <p>Programming language used for development.</p>
        </div>
        <div class="info-card">
            <h3>🧠 Scikit-learn</h3>
            <p>Machine learning model development.</p>
        </div>
        <div class="info-card">
            <h3>📊 Pandas</h3>
            <p>Dataset processing and analysis.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🌐 Streamlit</h3>
            <p>Interactive web application development.</p>
        </div>
        <div class="info-card">
            <h3>📝 NLP & TF-IDF</h3>
            <p>Text preprocessing and feature extraction.</p>
        </div>
        <div class="info-card">
            <h3>📈 Matplotlib</h3>
            <p>Data visualization and graphical analysis.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🌟 Project Benefits")
    st.markdown("""
- Helps identify potentially suspicious job advertisements.
- Provides automated text-based risk assessment.
- Demonstrates practical use of NLP and machine learning.
- Supports awareness of recruitment fraud.
""")
elif page == "⚙️ How It Works":

    page_header(
        "⚙️ How Our AI System Works",
        "Step-by-step working process of the fraud detection model",
    )

    steps = [
        ("01", "📥 Data Collection", "Job advertisement dataset is collected."),
        ("02", "🧹 Data Cleaning", "Missing values and unwanted text are processed."),
        ("03", "📝 Text Preprocessing", "Job descriptions are cleaned and prepared."),
        ("04", "🔢 TF-IDF Vectorization", "Text is converted into numerical features."),
        ("05", "🤖 Machine Learning", "The trained model predicts the job category."),
        ("06", "📊 Result Generation",
         "The application displays the prediction and estimated risk."),
    ]

    for number, title, description in steps:
        st.markdown(f"""
        <div class="info-card">
            <h3>{number} | {title}</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)
st.markdown("""
<div class="footer">
    <h3>🔍 AI-Powered Fake Job & Recruitment Fraud Analyzer</h3>
    <p>Powered by Artificial Intelligence | Machine Learning | NLP</p>
    <p>Academic Project - 2026</p>
</div>
""", unsafe_allow_html=True)            
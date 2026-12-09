from pathlib import Path
import importlib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="BookIQ | Intelligent Book Analytics",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load existing custom styling
css_files = sorted((BASE_DIR / "assets").glob("*.css"))

for css_file in css_files:
    st.markdown(
        "<style>" + css_file.read_text(encoding="utf-8") + "</style>",
        unsafe_allow_html=True
    )

# Additional dashboard styling
st.markdown("""
<style>
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.bookiq-hero {
    background: linear-gradient(
        120deg, #172554, #312e81, #4338ca
    );
    padding: 2.5rem;
    border-radius: 20px;
    margin-bottom: 1.5rem;
    color: white;
}

.bookiq-hero h1 {
    color: white;
    font-size: 2.7rem;
    margin: 0.5rem 0;
}

.bookiq-hero p {
    color: #e0e7ff;
    font-size: 1.05rem;
    line-height: 1.7;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.2);
    padding: 18px;
    border-radius: 14px;
}

.bookiq-footer {
    text-align: center;
    opacity: 0.65;
    padding: 20px;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

PAGES = {
    "Home": "home",
    "Explore Books": "explore_books",
    "Rating Prediction": "rating_prediction",
    "Recommendations": "recommendations",
    "Exploratory Data Analysis": "eda",
    "Data Preparation": "data_preparation",
    "Feature Engineering & NLP": "feature_engineering",
    "Model Performance": "model_performance",
    "Documentation": "documentation"
}

with st.sidebar:

    st.title("📚 BookIQ")
    st.caption("INTELLIGENT BOOK ANALYTICS")

    st.divider()

    st.markdown("**NAVIGATION**")

    selected_page = st.radio(
        "Choose a page",
        list(PAGES.keys()),
        label_visibility="collapsed"
    )

    st.divider()

    st.caption(
        "Machine Learning · NLP · Recommendation Systems"
    )

# Dynamic page loading
module_name = PAGES[selected_page]
module_path = BASE_DIR / "views" / f"{module_name}.py"

if module_path.exists():

    module = importlib.import_module(
        f"views.{module_name}"
    )

    module.render()

else:

    st.title(selected_page)

    st.info(
        "This page is currently under development "
        "and will be available in the completed application."
    )

st.divider()

st.markdown("""
<div class="bookiq-footer">
    BookIQ · Intelligent Book Analytics<br>
    Machine Learning · NLP · Recommendations
</div>
""", unsafe_allow_html=True)

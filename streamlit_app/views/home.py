from pathlib import Path
import json

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

DATA_DIR = (
    Path(__file__).resolve().parents[1] / "data"
)

COLORS = [
    "#6366F1",
    "#14B8A6",
    "#F59E0B",
    "#64748B"
]


@st.cache_data
def load_home_data():

    with open(
        DATA_DIR / "project_summary.json",
        encoding="utf-8"
    ) as file:
        summary = json.load(file)

    with open(
        DATA_DIR / "eda_summary.json",
        encoding="utf-8"
    ) as file:
        eda = json.load(file)

    catalog = pd.read_csv(
        DATA_DIR / "book_catalog.csv",
        dtype={"isbn": str}
    )

    models = pd.read_csv(
        DATA_DIR / "final_model_comparison.csv"
    )

    return summary, eda, catalog, models


def style_chart(fig, height=360):

    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        hoverlabel=dict(font_size=13)
    )

    return fig


def render():

    summary, eda, catalog, models = load_home_data()

    # --------------------------------------------------------
    # HERO SECTION
    # --------------------------------------------------------

    st.markdown("""
    <div class="bookiq-hero">
        <small>DATA SCIENCE · MACHINE LEARNING · NLP</small>
        <h1>Discover your next chapter.</h1>
        <p>
            An intelligent book analytics platform combining
            rating prediction, natural language processing,
            content-based recommendations and interactive
            research visualizations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # --------------------------------------------------------

    st.subheader("Project at a glance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Book Catalog",
        f"{summary['total_books']:,}"
    )

    c2.metric(
        "Description Coverage",
        f"{100 * summary['books_with_descriptions'] / summary['total_books']:.1f}%"
    )

    c3.metric(
        "Held-out Test RMSE",
        f"{summary['test_rmse']:.4f}"
    )

    c4.metric(
        "RMSE Reduction",
        f"{summary['baseline_improvement_pct']:.2f}%",
        help="Relative reduction compared with the naive baseline."
    )

    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Original Rating Records",
        f"{eda['original_rating_records']:,}"
    )

    c6.metric(
        "Unique Authors",
        f"{eda['unique_authors']:,}"
    )

    c7.metric(
        "Unique Publishers",
        f"{eda['unique_publishers']:,}"
    )

    c8.metric(
        "Model Experiments",
        len(models)
    )

    st.divider()

    # --------------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------------

    st.subheader("Dataset overview")

    left, right = st.columns(2)

    with left:

        coverage = pd.DataFrame({
            "Description": [
                "Available",
                "Unavailable"
            ],
            "Books": [
                summary["books_with_descriptions"],
                summary["books_without_descriptions"]
            ]
        })

        fig = px.pie(
            coverage,
            names="Description",
            values="Books",
            hole=0.72,
            color_discrete_sequence=[
                "#6366F1", "#64748B"
            ],
            title="Book Description Coverage"
        )

        fig.update_traces(
            textinfo="percent",
            hovertemplate="%{label}: %{value} books<extra></extra>"
        )

        fig.add_annotation(
            text=f"<b>{summary['total_books']:,}</b><br>Books",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=19)
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    with right:

        fig = px.histogram(
            catalog,
            x="mean_rating",
            nbins=25,
            color_discrete_sequence=["#6366F1"],
            title="Distribution of Mean Book Ratings",
            labels={"mean_rating": "Mean Rating"}
        )

        fig.update_layout(
            yaxis_title="Number of Books",
            bargap=0.08
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    st.divider()

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Predictive model performance")

    left, right = st.columns([2, 1])

    with left:

        performance = pd.DataFrame({
            "Model": [
                "Naive Baseline",
                "Extended Metadata",
                "Metadata + SVD"
            ],
            "Test RMSE": [
                summary["baseline_test_rmse"],
                summary["extended_metadata_test_rmse"],
                summary["test_rmse"]
            ]
        })

        fig = px.bar(
            performance,
            x="Test RMSE",
            y="Model",
            orientation="h",
            color="Model",
            color_discrete_sequence=[
                "#64748B", "#818CF8", "#14B8A6"
            ],
            text="Test RMSE",
            title="Held-out Test Performance"
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside"
        )

        fig.update_layout(
            showlegend=False,
            yaxis=dict(autorange="reversed"),
            xaxis=dict(range=[0, 0.62])
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

        st.caption("Lower RMSE indicates better predictive performance.")

    with right:

        st.markdown("#### Selected model")

        st.markdown(
            f"**{summary['selected_model']}**"
        )

        st.write(summary["text_representation"])

        st.metric(
            "Test MAE",
            f"{summary['test_mae']:.4f}"
        )

        st.metric(
            "Test R²",
            f"{summary['test_r2']:.4f}"
        )

        st.write(
            f"SVD components: {summary['svd_components']}"
        )

        st.write(
            f"Ridge alpha: {summary['ridge_alpha']}"
        )

    st.divider()

    # --------------------------------------------------------
    # RECOMMENDATION SYSTEM
    # --------------------------------------------------------

    st.subheader("Content-based recommendation system")

    r1, r2, r3, r4 = st.columns(4)

    r1.metric(
        "Eligible Books",
        f"{summary['recommendation_eligible_books']:,}"
    )

    r2.metric(
        "Query Success",
        f"{summary['recommendation_query_success_pct']:.1f}%"
    )

    r3.metric(
        "Top-5 Availability",
        f"{summary['full_top_5_availability_pct']:.1f}%"
    )

    r4.metric(
        "Catalog Coverage",
        f"{summary['eligible_catalog_coverage_pct']:.1f}%"
    )

    similarity = pd.DataFrame({
        "Comparison": [
            "All Distinct-Group Pairs",
            "Mean Top-5 Similarity",
            "Mean Top-1 Similarity"
        ],
        "Cosine Similarity": [
            summary["overall_pair_similarity"],
            summary["mean_top_5_similarity"],
            summary["mean_top_1_similarity"]
        ]
    })

    fig = px.bar(
        similarity,
        x="Comparison",
        y="Cosine Similarity",
        color="Comparison",
        color_discrete_sequence=COLORS,
        text="Cosine Similarity",
        title="Recommendation Similarity Comparison"
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        yaxis=dict(range=[0, 0.30])
    )

    st.plotly_chart(
        style_chart(fig),
        width="stretch"
    )

    st.caption(
        "Query success measures functional retrieval, "
        "not verified recommendation relevance or user satisfaction."
    )

    st.divider()

    # --------------------------------------------------------
    # RESEARCH FINDINGS
    # --------------------------------------------------------

    st.subheader("Key research findings")

    left, right = st.columns(2)

    with left:

        st.success(
            f"The selected model reduced held-out RMSE by "
            f"{summary['baseline_improvement_pct']:.2f}% "
            "relative to the naive baseline."
        )

        st.info(
            "All 1,130 books were preserved in the "
            "rating prediction catalog."
        )

    with right:

        st.warning(
            f"Textual features improved RMSE by only "
            f"{summary['incremental_nlp_improvement_pct']:.2f}% "
            "relative to extended metadata."
        )

        lower, upper = summary["nlp_bootstrap_ci"]

        st.write(
            f"95% bootstrap confidence interval for the "
            f"incremental RMSE reduction: "
            f"({lower:.4f}, {upper:.4f})."
        )

        st.caption(
            "The interval includes zero; the incremental "
            "benefit of NLP is therefore inconclusive."
        )

    st.divider()

    # --------------------------------------------------------
    # RESEARCH METHODOLOGY
    # --------------------------------------------------------

    st.subheader("Research workflow")

    steps = [
        ("01", "Data Preparation"),
        ("02", "NLP & Features"),
        ("03", "Predictive Modeling"),
        ("04", "Recommendations"),
        ("05", "Interactive Analytics")
    ]

    columns = st.columns(5)

    for column, (number, label) in zip(columns, steps):

        with column:

            st.markdown(f"### {number}")
            st.markdown(f"**{label}**")

    with st.expander("About the BookIQ project"):

        st.write(
            "BookIQ investigates whether textual book "
            "descriptions improve average rating prediction "
            "beyond structured bibliographic metadata."
        )

        st.write(
            "A separate content-based recommendation system "
            "uses TF-IDF and cosine similarity to identify "
            "books with related textual content."
        )

        st.write(
            "Predictive performance is evaluated using "
            "group-aware cross-validation and a reserved "
            "held-out test population."
        )

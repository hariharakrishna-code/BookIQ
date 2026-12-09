
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"
MUTED = "#94A3B8"


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data
def load_json(filename):

    with (DATA_DIR / filename).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


@st.cache_data
def load_csv(filename):

    return pd.read_csv(DATA_DIR / filename)


def section(number, title):

    st.header(f"{number} · {title}")


def show_chart(fig, key, height=360):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#E5E7EB",
            size=13
        ),
        height=height,
        margin=dict(
            l=25,
            r=30,
            t=65,
            b=35
        ),
        title_font=dict(size=19),
        legend_title_text=""
    )

    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=False
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key=key
    )


# ==========================================================
# MAIN PAGE
# ==========================================================

def render():

    try:

        summary = load_json(
            "project_summary.json"
        )

        quality = load_json(
            "data_quality_summary.json"
        )

        eda = load_json(
            "eda_summary.json"
        )

        raw = load_csv(
            "raw_data_summary.csv"
        )

        split = load_csv(
            "split_summary.csv"
        )

        features = load_csv(
            "feature_summary.csv"
        )

        models = load_csv(
            "final_model_comparison.csv"
        )

        thresholds = load_csv(
            "prediction_thresholds.csv"
        )

        groups = load_csv(
            "group_summary.csv"
        )

    except (OSError, ValueError) as error:

        st.error(
            f"Documentation assets could not be loaded: {error}"
        )

        return

    selected_threshold = thresholds.loc[
        thresholds["minimum_explicit_ratings"] == 30
    ].iloc[0]

    # ------------------------------------------------------
    # HERO
    # ------------------------------------------------------

    st.markdown(
        """
        <div class="bookiq-hero">
            <p>BOOKIQ · RESEARCH DOCUMENTATION</p>
            <h1>Understanding the research behind BookIQ.</h1>
            <p>
                Explore the data sources, methodological decisions,
                experimental design, research findings and
                reproducibility behind our book analytics,
                rating prediction and recommendation system.
            </p>
            <p>
                Research Methodology & Technical Documentation<br>
                Data Science · Machine Learning · NLP
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Research population",
        f'{summary["total_books"]:,} ISBNs'
    )

    c2.metric(
        "Usable descriptions",
        f'{quality["final_description_coverage_pct"]:.2f}%'
    )

    c3.metric(
        "Selected experiment",
        summary["selected_experiment"]
    )

    c4.metric(
        "Held-out RMSE",
        f'{summary["test_rmse"]:.4f}'
    )

    st.divider()

    # ------------------------------------------------------
    # DOCUMENTATION NAVIGATION
    # ------------------------------------------------------

    sections = [
        "Research Problem",
        "Dataset Provenance",
        "Population and Eligibility",
        "Metadata Enrichment",
        "Data Quality and Validation",
        "Feature Engineering and NLP",
        "Experimental Design",
        "Recommendation System",
        "Findings and Limitations",
        "Application Architecture",
        "Reproducibility",
        "References and Citations"
    ]

    selected = st.selectbox(
        "Explore documentation",
        ["All sections"] + sections,
        key="documentation_section"
    )

    def show(name):

        return (
            selected == "All sections"
            or selected == name
        )

    # ======================================================
    # 01 — RESEARCH PROBLEM
    # ======================================================

    if show("Research Problem"):

        section(
            "01",
            "Research Problem and Objectives"
        )

        st.markdown("""
        BookIQ investigates whether bibliographic metadata
        and natural language book descriptions can help
        predict the average explicit rating of a book.

        The project additionally investigates whether
        textual representations can support content-based
        discovery of similar books.

        ### Research questions

        1. How accurately can ISBN-level average explicit
           ratings be predicted using structured metadata?

        2. Does incorporating natural language descriptions
           improve predictive performance beyond structured
           metadata?

        3. Can dimensionality reduction produce useful
           lower-dimensional textual representations
           for rating prediction?

        4. Can textual similarity support content-based
           book recommendations?

        ### Unit of analysis

        Each modeling observation represents an ISBN-level
        book record rather than an individual reader,
        rating event or aggregated book title.

        ### Prediction target

        The target is the arithmetic mean of valid
        explicit ratings on the original 1–10 scale.
        Zero-valued implicit ratings are excluded.
        """)

        st.latex(
            r"\bar{r}_b="
            r"\frac{1}{n_b}"
            r"\sum_{i=1}^{n_b}r_{bi}"
        )

        st.caption(
            "Here, n denotes the number of explicit ratings "
            "for an eligible ISBN, and r denotes an individual "
            "explicit rating."
        )

        st.info(
            "BookIQ predicts aggregate book-level ratings. "
            "It does not predict how a particular reader "
            "will rate a book."
        )

        st.divider()

    # ======================================================
    # 02 — DATASET PROVENANCE
    # ======================================================

    if show("Dataset Provenance"):

        section(
            "02",
            "Dataset Provenance"
        )

        st.subheader("Book-Crossing dataset")

        # BOOKIQ_DATASET_PROVENANCE_ENHANCEMENT

        st.markdown("""
        #### Raw dataset acquisition

        The original Book-Crossing dataset is attributed
        to Ziegler and colleagues (2005). BookIQ uses a
        locally retained Book-Crossing archive containing
        the original books, ratings and users datasets.

        The archive size is 26,085,508 bytes. SHA-256
        comparisons confirmed that all three extracted
        research CSV files match their archive members.

        The historical download origin remains unconfirmed.
        freeCodeCamp is documented as a possible distribution
        mirror rather than a verified acquisition source.

        - [Possible Book-Crossing distribution mirror](https://cdn.freecodecamp.org/project-data/books/book-crossings.zip)
        - [Original dataset information](https://dbis.informatik.uni-freiburg.de/forschung/projekte/2nd-Gen-RS/index.html)
        - [Original research publication](https://doi.org/10.1145/1060745.1060754)

        The raw archive contains:

        - `BX-Books.csv`
        - `BX-Book-Ratings.csv`
        - `BX-Users.csv`

        Remote checksum verification of the freeCodeCamp
        archive returned HTTP 403 Forbidden. Therefore,
        byte-for-byte equivalence with that remote mirror
        has not been established.

        #### Earlier personalized recommendation research

        The initial cleaned dataset used in Notebooks 01
        and 02 matches the processed dataset from Bappy
        Ahmed's End-to-End-Books-Recommender-System project.

        - [Upstream GitHub repository](https://github.com/entbappy/End-to-End-Books-Recommender-System)

        SHA-256 comparison confirmed identical cleaned
        dataset files across the available local copies.

        The upstream software uses the MIT License,
        copyright 2025 Bappy Ahmed. Its original license
        is preserved in the BookIQ repository.

        This earlier research branch investigates
        personalized collaborative filtering. The current
        BookIQ application presents the subsequent
        metadata-enriched rating prediction and
        content-based recommendation research.

        #### External metadata enrichment

        Open Library, an Internet Archive initiative,
        provides additional edition-level and work-level
        metadata used for description enrichment.

        - [Open Library data dumps](https://openlibrary.org/developers/dumps)
        - [Edition metadata archive](https://openlibrary.org/data/ol_dump_editions_latest.txt.gz)
        - [Work metadata archive](https://openlibrary.org/data/ol_dump_works_latest.txt.gz)
        - [Open Library developer APIs](https://openlibrary.org/developers/api)

        #### Derived BookIQ analytical dataset

        The final analytical dataset is a processed and
        enriched derivative of the original sources,
        rather than an independently collected ratings
        dataset.

        Construction includes:

        1. Validation of raw Book-Crossing records.
        2. Separation of explicit and implicit ratings.
        3. ISBN-level rating aggregation.
        4. A minimum eligibility threshold of 30 explicit
           ratings per ISBN.
        5. Open Library metadata enrichment.
        6. Semantic metadata validation.
        7. Description cleaning and quality screening.
        8. Group-aware training and testing separation.
        """)

        p1, p2, p3 = st.columns(3)

        p1.metric("Eligible ISBNs", "1,130")
        p2.metric("With descriptions", "1,000")
        p3.metric("Without descriptions", "130")

        p4, p5, p6 = st.columns(3)

        p4.metric("Training ISBNs", "894")
        p5.metric("Held-out test ISBNs", "236")
        p6.metric("Unique split groups", "922")

        st.caption(
            "The final population preserves all eligible "
            "ISBNs, including books without usable descriptions."
        )

        st.info(
            "Open Library latest-dump URLs are rolling "
            "references. Exact reproduction of historical "
            "metadata requires the original downloaded "
            "snapshots or retained processed assets."
        )


        st.markdown("""
        The primary data source is the Book-Crossing
        dataset associated with Cai-Nicolas Ziegler
        and collaborators.

        It contains bibliographic book information,
        user-book rating interactions and user information.

        The final project begins with the raw Books,
        Ratings and Users files rather than the
        tutorial-filtered dataset used in the midterm.
        """)

        st.markdown(
            "[Original Book-Crossing dataset information](https://dbis.informatik.uni-freiburg.de/forschung/projekte/2nd-Gen-RS/index.html)"
        )

        st.dataframe(
            raw,
            hide_index=True,
            width="stretch",
            column_config={
                "Rows": st.column_config.NumberColumn(
                    format="%d"
                ),
                "Columns": st.column_config.NumberColumn(
                    format="%d"
                ),
                "Missing Values": st.column_config.NumberColumn(
                    format="%d"
                )
            }
        )

        with st.expander(
            "Difference between the midterm and final datasets"
        ):

            st.markdown("""
            The midterm project used a tutorial-derived
            dataset that had already undergone filtering.

            According to the midterm feedback, that pipeline
            retained users with at least 200 ratings and
            books with at least 50 ratings, and removed
            duplicate records.

            The final project instead starts from the raw
            Book-Crossing files and constructs a new
            ISBN-level population using explicit ratings.

            The previous tutorial filters are therefore
            not treated as the final project's eligibility
            criteria.
            """)

        st.subheader("Open Library")

        st.markdown("""
        Open Library, a project of the Internet Archive,
        provides supplementary edition-level and work-level
        bibliographic metadata and textual descriptions.

        The enrichment process uses Open Library records
        to obtain textual information unavailable in the
        original Book-Crossing book metadata.

        Edition and work records are distinguished because
        different ISBNs may represent different editions
        of the same underlying literary work.
        """)

        st.markdown(
            "[Open Library](https://openlibrary.org/) · "
            "[Bulk data dumps]"
            "(https://openlibrary.org/developers/dumps) · "
            "[Developer documentation]"
            "(https://openlibrary.org/developers)"
        )

        st.divider()

    # ======================================================
    # 03 — POPULATION AND ELIGIBILITY
    # ======================================================

    if show("Population and Eligibility"):

        section(
            "03",
            "Population and Eligibility"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Raw rating records",
            f'{eda["original_rating_records"]:,}'
        )

        c2.metric(
            "Explicit rating records",
            f'{eda["explicit_rating_records"]:,}'
        )

        c3.metric(
            "Zero-valued ratings",
            f'{eda["zero_rating_records"]:,}'
        )

        rating_types = pd.DataFrame({
            "Rating type": [
                "Explicit ratings (1–10)",
                "Implicit ratings (0)"
            ],
            "Records": [
                eda["explicit_rating_records"],
                eda["zero_rating_records"]
            ]
        })

        fig = px.pie(
            rating_types,
            names="Rating type",
            values="Records",
            hole=0.65,
            title="Raw rating record composition",
            color="Rating type",
            color_discrete_map={
                "Explicit ratings (1–10)": SECONDARY,
                "Implicit ratings (0)": PRIMARY
            }
        )

        fig.update_traces(
            textinfo="percent",
            textposition="inside"
        )

        show_chart(
            fig,
            "doc_rating_composition",
            340
        )

        st.markdown("""
        Zero-valued ratings represent implicit feedback
        rather than an explicit score of zero.

        They are excluded before calculating the
        book-level average explicit rating.

        The modeling population requires at least
        **30 explicit ratings per ISBN**.

        This threshold reduces dependence on very small
        rating samples, although it also restricts the
        analysis to books with sufficient rating activity.
        """)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Minimum explicit ratings",
            "30"
        )

        c2.metric(
            "Eligible ISBNs",
            f'{summary["total_books"]:,}'
        )

        c3.metric(
            "Explicit ratings in eligible population",
            f'{int(selected_threshold["total_explicit_ratings"]):,}'
        )

        st.subheader("Eligibility threshold assessment")

        fig = px.line(
            thresholds,
            x="minimum_explicit_ratings",
            y="eligible_isbns",
            markers=True,
            log_y=True,
            title="Eligible ISBNs across rating thresholds",
            labels={
                "minimum_explicit_ratings":
                    "Minimum explicit ratings per ISBN",
                "eligible_isbns":
                    "Eligible ISBNs (log scale)"
            }
        )

        fig.update_traces(
            line_color=PRIMARY,
            marker_size=8
        )

        fig.add_vline(
            x=30,
            line_dash="dash",
            line_color=SECONDARY,
            annotation_text="Selected threshold"
        )

        show_chart(
            fig,
            "doc_eligibility",
            370
        )

        st.info(
            "Rating counts are calculated per ISBN. "
            "Counts aggregated across book titles may "
            "combine multiple editions and must not be "
            "interpreted as ISBN-level popularity."
        )

        st.caption(
            "The raw explicit-rating count precedes later "
            "catalog matching and population eligibility filters."
        )

        st.divider()

    # ======================================================
    # 04 — METADATA ENRICHMENT
    # ======================================================

    if show("Metadata Enrichment"):

        section(
            "04",
            "Open Library Metadata Enrichment"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Eligible external metadata",
            f'{quality["external_metadata_eligible"]:,}'
        )

        c2.metric(
            "Original descriptions",
            f'{quality["books_with_original_descriptions"]:,}'
        )

        c3.metric(
            "Final usable descriptions",
            f'{quality["books_with_final_descriptions"]:,}'
        )

        st.markdown("""
        The enrichment workflow connects Book-Crossing
        ISBNs to Open Library edition records and
        their associated work records.

        ### Enrichment workflow

        1. Identify the eligible ISBN population.
        2. Retrieve corresponding edition metadata.
        3. Identify and retrieve associated work records.
        4. Assess title and author consistency.
        5. Resolve or exclude conflicting metadata.
        6. Extract edition and work descriptions.
        7. Screen and clean description candidates.
        8. Select one eligible description per ISBN.

        Work-level descriptions are preferred when
        eligible. Edition-level descriptions are
        available as a fallback.

        Books without eligible descriptions remain in
        the predictive modeling population.
        """)

        coverage = pd.DataFrame({
            "Stage": [
                "Eligible ISBN population",
                "Eligible external metadata",
                "Original description available",
                "Final usable description"
            ],
            "ISBNs": [
                summary["total_books"],
                quality["external_metadata_eligible"],
                quality["books_with_original_descriptions"],
                quality["books_with_final_descriptions"]
            ]
        })

        coverage["Coverage (%)"] = (
            coverage["ISBNs"]
            / summary["total_books"] * 100
        )

        fig = px.bar(
            coverage,
            x="ISBNs",
            y="Stage",
            orientation="h",
            text="ISBNs",
            title="Metadata and description coverage",
            color="Stage",
            color_discrete_sequence=[
                MUTED,
                PRIMARY,
                "#818CF8",
                SECONDARY
            ]
        )

        fig.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            cliponaxis=False
        )

        fig.update_layout(
            showlegend=False,
            yaxis_title=""
        )

        fig.update_xaxes(
            range=[
                0,
                summary["total_books"] * 1.15
            ]
        )

        show_chart(
            fig,
            "doc_enrichment",
            380
        )

        st.dataframe(
            coverage.round(2),
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (coverage.round(2)).columns},
        )

        st.caption(
            "These values represent successive coverage "
            "measures, not mutually exclusive categories."
        )

        st.divider()

    # ======================================================
    # 05 — DATA QUALITY AND VALIDATION
    # ======================================================

    if show("Data Quality and Validation"):

        section(
            "05",
            "Data Quality and Leakage Prevention"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Description records reviewed",
            f'{quality["description_records_reviewed"]:,}'
        )

        c2.metric(
            "Flagged records",
            f'{quality["flagged_description_records"]:,}'
        )

        c3.metric(
            "Eligible description records",
            f'{quality["eligible_description_records"]:,}'
        )

        st.subheader("Metadata and description validation")

        st.markdown("""
        Title and author consistency checks reduce the
        risk of attaching unrelated external metadata
        to Book-Crossing ISBNs.

        Description screening considers language,
        minimum length, duplication, formatting,
        content quality and potentially rating-related
        text.

        Flagged records are reviewed or assessed against
        eligibility rules. A flag does not necessarily
        mean that a description must be excluded.

        Metadata screening reduces identifiable
        inconsistencies but cannot guarantee complete
        accuracy.
        """)

        st.subheader("Group-aware splitting")

        st.markdown("""
        ISBNs are connected into split groups using:

        - Shared eligible Open Library work identifiers.
        - Exact normalized nonempty descriptions.
        - Matching normalized title-author combinations.

        Connected ISBNs remain in the same group,
        reducing the risk that related editions appear
        across training and testing partitions.
        """)

        st.dataframe(
            groups.rename(columns={
                "metric": "Grouping metric",
                "value": "Value"
            }),
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (groups.rename(columns={
                "metric": "Grouping metric",
                "value": "Value"
            })).columns},
        )

        st.subheader("Training and testing partitions")

        st.dataframe(
            split.rename(columns={
                "dataset": "Dataset",
                "isbn_count": "ISBNs",
                "unique_groups": "Unique groups",
                "with_description": "With description",
                "without_description": "Without description",
                "population_percentage": "Population (%)",
                "description_coverage_percentage":
                    "Description coverage (%)"
            }),
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (split.rename(columns={
                "dataset": "Dataset",
                "isbn_count": "ISBNs",
                "unique_groups": "Unique groups",
                "with_description": "With description",
                "without_description": "Without description",
                "population_percentage": "Population (%)",
                "description_coverage_percentage":
                    "Description coverage (%)"
            })).columns},
        )

        st.subheader("Predictive evaluation safeguards")

        left, right = st.columns(2)

        with left:

            st.markdown("""
            **Data partitioning**

            - Group-aware held-out split.
            - Five-fold grouped cross-validation.
            - Common test population across experiments.
            - Model selection using validation performance.
            """)

        with right:

            st.markdown("""
            **Feature construction**

            - Training-derived vocabulary.
            - Training-derived IDF weights.
            - Training-only SVD fitting.
            - Fold-specific learned transformations.
            - Exclusion of target-derived statistics.
            """)

        st.markdown("""
        Explicit rating count is excluded from the
        primary predictive feature sets as a conservative
        feature-availability decision.

        Rating count is not inherently target leakage:
        its suitability depends on when the information
        becomes available and the intended prediction
        setting.
        """)

        st.caption(
            "Grouping reduces detectable overlap but may "
            "miss paraphrased descriptions or variant "
            "title-author combinations."
        )

        st.divider()

    # ======================================================
    # 06 — FEATURE ENGINEERING AND NLP
    # ======================================================

    if show("Feature Engineering and NLP"):

        section(
            "06",
            "Feature Engineering and NLP"
        )

        st.subheader("Structured metadata")

        st.markdown("""
        Structured representations use bibliographic
        information derived from author, publisher,
        publication year and title.

        Extended metadata also captures description
        availability and description length.
        """)

        st.subheader("Text preprocessing")

        st.markdown("""
        Description preprocessing includes Unicode
        normalization, case normalization, tokenization
        and stop-word removal while preserving selected
        negation terms.

        Missing descriptions are represented by empty
        text rather than fabricated content.
        """)

        bow_row = features.loc[
            features["feature_id"] == "F03"
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Vocabulary features",
            f'{int(bow_row["textual_features"]):,}'
        )

        c2.metric(
            "Feature representations",
            len(features)
        )

        c3.metric(
            "Selected SVD components",
            summary["svd_components"]
        )

        tab1, tab2, tab3 = st.tabs([
            "Bag-of-Words",
            "TF-IDF",
            "Truncated SVD"
        ])

        with tab1:

            st.markdown("""
            Bag-of-Words represents a description using
            token occurrence counts.

            Each feature corresponds to a vocabulary
            term learned from training descriptions.

            The representation preserves term frequency
            but does not preserve complete word order.
            """)

            st.latex(
                r"X_{ij}=\mathrm{count}(t_j,d_i)"
            )

        with tab2:

            st.markdown("""
            TF-IDF reduces the relative importance of
            terms that occur in many documents while
            emphasizing more distinctive terms.

            The implementation uses smoothed IDF
            weighting and L2 normalization.
            """)

            st.latex(
                r"\mathrm{idf}(t)="
                r"\log\left("
                r"\frac{1+N}{1+\mathrm{df}(t)}"
                r"\right)+1"
            )

            st.latex(
                r"\mathrm{tfidf}(t,d)="
                r"\mathrm{tf}(t,d)"
                r"\times\mathrm{idf}(t)"
            )

            st.caption(
                "The resulting document vectors are "
                "subsequently L2-normalized."
            )

        with tab3:

            st.markdown("""
            Truncated SVD transforms high-dimensional
            sparse textual representations into a
            smaller set of dense numerical components.

            Candidate dimensionalities are compared
            during model development.

            The selected configuration retains
            300 SVD components.
            """)

            st.latex(
                r"X\approx U_k\Sigma_kV_k^\top"
            )

            st.caption(
                "Truncated SVD is applied without the "
                "mean-centering step used in conventional PCA."
            )

        st.subheader("Exported feature representations")

        feature_display = features[[
            "representation",
            "structured_features",
            "textual_features",
            "total_features",
            "matrix_type"
        ]].rename(columns={
            "representation": "Representation",
            "structured_features": "Structured",
            "textual_features": "Textual",
            "total_features": "Total features",
            "matrix_type": "Matrix type"
        })

        st.dataframe(
            feature_display,
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (feature_display).columns},
        )

        st.caption(
            "Displayed feature dimensions describe "
            "full-training exported representations. "
            "Fold-specific dimensions may differ."
        )

        st.divider()

    # ======================================================
    # 07 — EXPERIMENTAL DESIGN
    # ======================================================

    if show("Experimental Design"):

        section(
            "07",
            "Experimental Design and Model Selection"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Training ISBNs",
            f'{summary["training_books"]:,}'
        )

        c2.metric(
            "Held-out ISBNs",
            f'{summary["testing_books"]:,}'
        )

        c3.metric(
            "Validation folds",
            "5"
        )

        c4.metric(
            "Experiments",
            len(models)
        )

        st.markdown("""
        The experiments compare a naive training-mean
        baseline, structured metadata models, combined
        metadata-text models, a text-only model and
        an alternative nonlinear model.

        Model selection uses grouped cross-validation
        RMSE rather than the lowest observed test error.
        """)

        st.subheader("Evaluation metrics")

        tab1, tab2, tab3 = st.tabs([
            "RMSE",
            "MAE",
            "R²"
        ])

        with tab1:

            st.latex(
                r"\mathrm{RMSE}="
                r"\sqrt{\frac{1}{n}"
                r"\sum_{i=1}^{n}"
                r"(y_i-\hat{y}_i)^2}"
            )

            st.markdown("""
            Root mean squared error penalizes larger
            prediction errors more strongly.

            Lower values indicate better performance.
            """)

        with tab2:

            st.latex(
                r"\mathrm{MAE}="
                r"\frac{1}{n}"
                r"\sum_{i=1}^{n}"
                r"|y_i-\hat{y}_i|"
            )

            st.markdown("""
            Mean absolute error describes the average
            magnitude of prediction errors in rating points.
            """)

        with tab3:

            st.latex(
                r"R^2=1-"
                r"\frac{\sum_i(y_i-\hat{y}_i)^2}"
                r"{\sum_i(y_i-\bar{y})^2}"
            )

            st.markdown("""
            R² compares prediction error with variation
            around the observed target mean.

            It is dimensionless and is not a
            classification accuracy percentage.
            """)

        st.subheader("Selected model")

        configuration = pd.DataFrame({
            "Parameter": [
                "Experiment",
                "Estimator",
                "Text representation",
                "Ridge alpha",
                "SVD components",
                "Cross-validation RMSE",
                "Held-out RMSE",
                "Held-out MAE",
                "Held-out R²"
            ],
            "Value": [
                summary["selected_experiment"],
                summary["selected_model"],
                summary["text_representation"],
                str(summary["ridge_alpha"]),
                str(summary["svd_components"]),
                f'{summary["cv_rmse"]:.4f}',
                f'{summary["test_rmse"]:.4f}',
                f'{summary["test_mae"]:.4f}',
                f'{summary["test_r2"]:.4f}'
            ]
        })

        st.dataframe(
            configuration,
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (configuration).columns},
        )

        comparison = models[[
            "Rank",
            "Experiment",
            "Model",
            "Representation",
            "CV_RMSE",
            "Test_RMSE",
            "Selected_Model"
        ]].rename(columns={
            "CV_RMSE": "CV RMSE",
            "Test_RMSE": "Test RMSE",
            "Selected_Model": "Selected"
        })

        st.dataframe(
            comparison.round(4),
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (comparison.round(4)).columns},
        )

        st.info(
            "E06 is retained because it achieved the "
            "lowest cross-validation RMSE. E05 achieved "
            "a slightly lower held-out RMSE, but the "
            "test set is not used to reselect the model."
        )

        st.divider()

    # ======================================================
    # 08 — RECOMMENDATION SYSTEM
    # ======================================================

    if show("Recommendation System"):

        section(
            "08",
            "Content-Based Recommendation System"
        )

        st.markdown("""
        BookIQ uses textual book representations to
        identify books with similar descriptive content.

        Cosine similarity measures the alignment
        between feature vectors.
        """)

        st.latex(
            r"\mathrm{cosine}(a,b)="
            r"\frac{a^\top b}"
            r"{\|a\|_2\|b\|_2}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Eligible recommendation catalog",
            f'{summary["recommendation_eligible_books"]:,}'
        )

        c2.metric(
            "Query success",
            f'{summary["recommendation_query_success_pct"]:.1f}%'
        )

        c3.metric(
            "Full top-5 availability",
            f'{summary["full_top_5_availability_pct"]:.1f}%'
        )

        c4, c5, c6 = st.columns(3)

        c4.metric(
            "Eligible catalog coverage",
            f'{summary["eligible_catalog_coverage_pct"]:.1f}%'
        )

        c5.metric(
            "Mean top-1 similarity",
            f'{summary["mean_top_1_similarity"]:.4f}'
        )

        c6.metric(
            "Mean top-5 similarity",
            f'{summary["mean_top_5_similarity"]:.4f}'
        )

        similarity = pd.DataFrame({
            "Comparison": [
                "Overall pair similarity",
                "Mean top-5 similarity",
                "Mean top-1 similarity"
            ],
            "Cosine similarity": [
                summary["overall_pair_similarity"],
                summary["mean_top_5_similarity"],
                summary["mean_top_1_similarity"]
            ]
        })

        fig = px.bar(
            similarity,
            x="Comparison",
            y="Cosine similarity",
            text="Cosine similarity",
            title="Observed recommendation similarity",
            color="Comparison",
            color_discrete_sequence=[
                MUTED,
                PRIMARY,
                SECONDARY
            ]
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside",
            cliponaxis=False
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title=""
        )

        fig.update_yaxes(
            range=[
                0,
                similarity["Cosine similarity"].max() * 1.25
            ]
        )

        show_chart(
            fig,
            "doc_recommendation_similarity",
            370
        )

        st.markdown("""
        ### Interpretation

        The system is content-based rather than
        personalized collaborative filtering.

        Similar descriptions may indicate related
        themes or subject matter, but they do not
        establish identical reader preferences,
        book quality or recommendation relevance.

        Recommendation metrics describe the behavior
        and coverage of the eligible catalog.
        """)

        st.warning(
            "Query success, top-5 availability and cosine "
            "similarity are not measurements of user "
            "satisfaction or recommendation accuracy."
        )

        st.divider()

    # ======================================================
    # 09 — FINDINGS AND LIMITATIONS
    # ======================================================

    if show("Findings and Limitations"):

        section(
            "09",
            "Research Findings and Limitations"
        )

        lower, upper = summary["nlp_bootstrap_ci"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Baseline RMSE reduction",
            f'{summary["baseline_improvement_pct"]:.2f}%'
        )

        c2.metric(
            "Incremental NLP improvement",
            f'{summary["incremental_nlp_improvement_pct"]:.2f}%'
        )

        c3.metric(
            "Held-out R²",
            f'{summary["test_r2"]:.4f}'
        )

        st.markdown(f"""
        ### Finding 1 — Metadata enrichment

        Usable descriptions were obtained for
        **{summary["books_with_descriptions"]:,} of
        {summary["total_books"]:,} ISBNs**.

        This represents
        **{quality["final_description_coverage_pct"]:.2f}%**
        of the eligible modeling population.

        Books without usable descriptions were retained
        rather than removed from the predictive evaluation.

        ### Finding 2 — Predictive performance

        The selected model achieved a held-out RMSE
        of **{summary["test_rmse"]:.4f}**, compared with
        **{summary["baseline_test_rmse"]:.4f}** for the
        training-mean baseline.

        This is an observed relative RMSE reduction of
        **{summary["baseline_improvement_pct"]:.2f}%**.
        """)

        performance = pd.DataFrame({
            "Representation": [
                "Training mean",
                "Extended metadata",
                "Metadata + NLP"
            ],
            "Test RMSE": [
                summary["baseline_test_rmse"],
                summary["extended_metadata_test_rmse"],
                summary["test_rmse"]
            ]
        })

        fig = px.bar(
            performance,
            x="Representation",
            y="Test RMSE",
            text="Test RMSE",
            color="Representation",
            title="Observed held-out prediction performance",
            color_discrete_map={
                "Training mean": ACCENT,
                "Extended metadata": PRIMARY,
                "Metadata + NLP": SECONDARY
            }
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside",
            cliponaxis=False
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title=""
        )

        fig.update_yaxes(
            range=[
                0,
                performance["Test RMSE"].max() * 1.2
            ]
        )

        show_chart(
            fig,
            "doc_final_performance",
            370
        )

        st.markdown(f"""
        ### Finding 3 — Incremental contribution of NLP

        Extended metadata achieved a test RMSE of
        **{summary["extended_metadata_test_rmse"]:.4f}**.

        Adding the selected textual representation
        produced an observed relative RMSE reduction
        of **{summary["incremental_nlp_improvement_pct"]:.2f}%**.

        The reported bootstrap interval for the
        absolute RMSE improvement is
        **[{lower:.5f}, {upper:.5f}]**.
        """)

        improvement = (
            summary["extended_metadata_test_rmse"]
            - summary["test_rmse"]
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=[lower, upper],
                y=["NLP improvement", "NLP improvement"],
                mode="lines+markers",
                line=dict(
                    color=PRIMARY,
                    width=4
                ),
                marker=dict(size=8),
                name="Bootstrap interval"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[improvement],
                y=["NLP improvement"],
                mode="markers",
                marker=dict(
                    color=SECONDARY,
                    size=14
                ),
                name="Observed improvement"
            )
        )

        fig.add_vline(
            x=0,
            line_color=ACCENT,
            line_dash="dash"
        )

        fig.update_layout(
            title="Uncertainty in incremental NLP improvement",
            xaxis_title="RMSE(E03) − RMSE(E06)",
            yaxis_title=""
        )

        show_chart(
            fig,
            "doc_nlp_uncertainty",
            290
        )

        st.warning(
            "The bootstrap interval includes zero. "
            "The available evidence is insufficient "
            "to establish a reliable incremental "
            "predictive improvement from NLP."
        )

        st.markdown(f"""
        ### Finding 4 — Explained variation

        The selected model achieved a held-out R²
        of **{summary["test_r2"]:.4f}**.

        A substantial proportion of book-level rating
        variation remains unexplained by the available
        metadata and textual features.
        """)

        st.subheader("Methodological limitations")

        limitations = [
            (
                "Historical data",
                "Book-Crossing reflects historical user behavior "
                "and may not represent current reading preferences."
            ),
            (
                "Population selection",
                "The minimum rating threshold favors books "
                "with sufficient observed rating activity."
            ),
            (
                "Subjectivity of ratings",
                "Mean ratings conceal individual preferences "
                "and differences in reader rating generosity."
            ),
            (
                "Incomplete metadata",
                "External descriptions may be unavailable, "
                "incomplete or imperfectly matched."
            ),
            (
                "Text representation",
                "Unigram features do not preserve complete "
                "word order, context or narrative meaning."
            ),
            (
                "Prediction compression",
                "Regularized predictions may have a narrower "
                "range than observed ratings, contributing "
                "to underprediction of high ratings and "
                "overprediction of low ratings."
            ),
            (
                "Limited NLP evidence",
                "The observed incremental improvement is "
                "small and its bootstrap interval includes zero."
            ),
            (
                "Residual semantic overlap",
                "Grouping reduces identifiable edition overlap "
                "but cannot eliminate every semantic relationship."
            ),
            (
                "Recommendation evaluation",
                "Cosine similarity does not independently "
                "establish recommendation relevance."
            ),
            (
                "External validity",
                "Results have not been established for "
                "independent datasets or the entire book catalog."
            ),
            (
                "Causal interpretation",
                "Observed relationships do not establish "
                "causal effects of book attributes on ratings."
            )
        ]

        for title, explanation in limitations:

            with st.expander(title):

                st.write(explanation)

        st.subheader("Overall conclusion")

        st.markdown("""
        Structured metadata provides useful predictive
        information relative to the training-mean baseline.

        Adding textual descriptions produces a small
        observed improvement over extended metadata,
        but the uncertainty analysis does not establish
        a reliable incremental benefit.

        Textual representations also provide a practical
        basis for content-based book discovery, subject
        to the limitations of similarity-based evaluation.
        """)

        st.divider()

    # ======================================================
    # 10 — APPLICATION ARCHITECTURE
    # ======================================================

    if show("Application Architecture"):

        section(
            "10",
            "Application Architecture"
        )

        st.markdown("""
        BookIQ separates offline research and analytical
        processing from the interactive Streamlit
        presentation layer.

        Exported analytical assets support the
        application without rerunning the complete
        research pipeline whenever a page is opened.
        """)

        architecture = pd.DataFrame({
            "Layer": [
                "Source data",
                "Data preparation",
                "Metadata enrichment",
                "Feature engineering",
                "Predictive modeling",
                "Recommendation analysis",
                "Asset export",
                "Presentation"
            ],
            "Responsibility": [
                "Book-Crossing and Open Library",
                "Cleaning and ISBN eligibility",
                "Edition and work description matching",
                "Metadata, BoW, TF-IDF and SVD",
                "Grouped model selection and evaluation",
                "Textual similarity and catalog evaluation",
                "Persist analytical results",
                "Interactive Streamlit application"
            ]
        })

        st.dataframe(
            architecture,
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (architecture).columns},
        )

        st.subheader("Application pages")

        pages = pd.DataFrame({
            "Page": [
                "Home",
                "Explore Books",
                "Rating Prediction",
                "Recommendations",
                "Exploratory Data Analysis",
                "Data Preparation",
                "Feature Engineering & NLP",
                "Model Performance",
                "Documentation"
            ],
            "Purpose": [
                "Research overview and key findings",
                "Explore the ISBN-level catalog",
                "Inspect book rating predictions",
                "Discover textually similar books",
                "Analyze rating and metadata patterns",
                "Explain data cleaning and validation",
                "Explain structured and textual features",
                "Compare models and prediction errors",
                "Document research methodology"
            ]
        })

        st.dataframe(
            pages,
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (pages).columns},
        )

        with st.expander("Application directory structure"):

            st.code(
                """streamlit_app/
├── app.py
├── requirements.txt
├── assets/
├── data/
├── utils/
└── views/
    ├── __init__.py
    ├── home.py
    ├── explore_books.py
    ├── rating_prediction.py
    ├── recommendations.py
    ├── eda.py
    ├── data_preparation.py
    ├── feature_engineering.py
    ├── model_performance.py
    └── documentation.py""",
                language="text"
            )

        st.divider()

    # ======================================================
    # 11 — REPRODUCIBILITY
    # ======================================================

    if show("Reproducibility"):

        section(
            "11",
            "Reproducibility and Installation"
        )

        st.subheader("Running the application locally")

        st.markdown("""
        From the directory containing the Streamlit
        application's `app.py` and `requirements.txt`,
        create a Python environment, install the
        dependencies and launch the application.
        """)

        tab1, tab2 = st.tabs([
            "macOS / Linux",
            "Windows"
        ])

        with tab1:

            st.code(
                """python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py""",
                language="bash"
            )

        with tab2:

            st.code(
                r"""python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py""",
                language="powershell"
            )

        st.markdown(
            "The application normally opens at "
            "`http://localhost:8501`."
        )

        st.subheader("Research workflow")

        st.markdown("""
        The complete analytical workflow follows
        the following sequence:

        1. Load the raw Book-Crossing datasets.
        2. Inspect and validate source records.
        3. Separate explicit and implicit ratings.
        4. Construct the eligible ISBN population.
        5. Retrieve Open Library metadata.
        6. Validate edition and work associations.
        7. Clean and select textual descriptions.
        8. Construct group-aware dataset partitions.
        9. Develop structured and textual features.
        10. Conduct grouped model-selection experiments.
        11. Evaluate held-out predictions.
        12. Construct and evaluate recommendations.
        13. Export analytical assets.
        14. Launch the Streamlit application.
        """)

        st.subheader("Application dependencies")

        requirements_path = APP_DIR / "requirements.txt"

        if requirements_path.is_file():

            with st.expander("View dependency requirements"):

                st.code(
                    requirements_path.read_text(
                        encoding="utf-8"
                    ),
                    language="text"
                )

        st.markdown("""
        ### Reproducibility scope

        Running the application requires the application
        source files, exported analytical assets and
        compatible dependencies.

        Reproducing the complete research pipeline also
        requires the original Book-Crossing data,
        Open Library metadata resources, the research
        notebook and its computational environment.

        The documentation module resolves its data
        paths relative to the application directory.
        """)

        st.divider()

    # ======================================================
    # 12 — REFERENCES AND CITATIONS
    # ======================================================

    if show("References and Citations"):

        section(
            "12",
            "References and Citations"
        )

        st.subheader("Primary data sources")

        # BOOKIQ_ACQUISITION_REFERENCE_ENHANCEMENT

        st.markdown("""
        #### Dataset acquisition and reproducibility

        **Book-Crossing dataset and possible mirror**

        The locally retained archive was verified against
        all three extracted research CSV files.

        freeCodeCamp is a possible distribution mirror.
        Direct remote checksum verification returned
        HTTP 403 Forbidden, so the historical acquisition
        source remains unconfirmed.

        - [Possible dataset distribution mirror](https://cdn.freecodecamp.org/project-data/books/book-crossings.zip)

        **Earlier cleaned dataset and software attribution**

        Ahmed, B. (2025).
        End-to-End-Books-Recommender-System.

        - [Upstream repository](https://github.com/entbappy/End-to-End-Books-Recommender-System)

        Software license: MIT License.
        Copyright 2025 Bappy Ahmed.

        The initial cleaned dataset used in Notebooks 01
        and 02 was verified against the corresponding
        locally retained upstream dataset.

        **Open Library bulk metadata sources**

        Internet Archive. Open Library data dumps
        and developer resources.

        - [Data dump documentation](https://openlibrary.org/developers/dumps)
        - [Edition records](https://openlibrary.org/data/ol_dump_editions_latest.txt.gz)
        - [Work records](https://openlibrary.org/data/ol_dump_works_latest.txt.gz)
        - [Developer APIs](https://openlibrary.org/developers/api)

        **Derived analytical dataset**

        BookIQ analytical dataset, constructed from
        Book-Crossing ratings and Open Library metadata
        through the documented preprocessing, eligibility,
        enrichment and validation workflow.

        The original dataset creators retain attribution.
        BookIQ's processed dataset is a derived research
        artifact and should not be represented as an
        independently collected ratings dataset.

        **Reproducibility and redistribution limitations**

        The Open Library latest-dump URLs are mutable.
        Exact historical dump versions and checksums
        were not recorded.

        Public availability of source data does not
        automatically establish redistribution rights.
        The upstream MIT software license does not
        independently establish dataset redistribution
        permissions.

        Redistribution permissions for individual
        full-text book descriptions remain unverified.

        Additional provenance and attribution details
        are documented in DATA_SOURCES.md and
        THIRD_PARTY_NOTICES.md in the BookIQ repository.
        """)


        st.markdown("""
        **1. Book-Crossing dataset**

        Ziegler, C.-N., McNee, S. M., Konstan, J. A.,
        & Lausen, G. (2005). Improving recommendation
        lists through topic diversification.
        Proceedings of the 14th International Conference
        on World Wide Web.

        - [Original dataset information](https://dbis.informatik.uni-freiburg.de/forschung/projekte/2nd-Gen-RS/index.html)
        - [Research paper DOI](https://doi.org/10.1145/1060745.1060754)

        **2. Open Library — Internet Archive**

        Supplementary edition-level and work-level
        bibliographic metadata and book descriptions.

        - [Open Library](https://openlibrary.org/)
        - [Open Library data dumps](https://openlibrary.org/developers/dumps)
        - [Developer documentation](https://openlibrary.org/developers)
        """)

        st.subheader("Methodological references")

        st.markdown("""
        **3. Scikit-learn**

        Documentation for the feature extraction,
        dimensionality reduction, model development
        and evaluation methods used in the project.

        - [Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html)
        - [CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html)
        - [TfidfTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html)
        - [Truncated SVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)
        - [Ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
        - [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
        - [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
        - [Cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)
        """)

        st.subheader("Application and visualization tools")

        st.markdown("""
        - [Python](https://docs.python.org/3/)
        - [Pandas](https://pandas.pydata.org/docs/)
        - [NumPy](https://numpy.org/doc/)
        - [SciPy](https://docs.scipy.org/doc/scipy/)
        - [Streamlit](https://docs.streamlit.io/)
        - [Plotly](https://plotly.com/python/)
        """)

        st.divider()

        st.markdown("""

        """)

    st.divider()

    st.caption(
        "BookIQ · Research Documentation · "
        "Intelligent Book Analytics"
    )

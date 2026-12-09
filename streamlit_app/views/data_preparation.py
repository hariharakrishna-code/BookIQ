from pathlib import Path
import json

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"


@st.cache_data
def load_preparation_data():

    with open(
        DATA_DIR / "data_quality_summary.json",
        encoding="utf-8"
    ) as f:
        quality = json.load(f)

    with open(
        DATA_DIR / "eda_summary.json",
        encoding="utf-8"
    ) as f:
        eda = json.load(f)

    raw = pd.read_csv(
        DATA_DIR / "raw_data_summary.csv"
    )

    coverage = pd.read_csv(
        DATA_DIR / "metadata_coverage.csv"
    )

    groups = pd.read_csv(
        DATA_DIR / "group_summary.csv"
    )

    splits = pd.read_csv(
        DATA_DIR / "split_summary.csv"
    )

    inventory = pd.read_csv(
        DATA_DIR / "metadata_inventory.csv"
    )

    return quality, eda, raw, coverage, groups, splits, inventory


def show_chart(fig, key, height=380):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB", size=13),
        height=height,
        margin=dict(l=20, r=30, t=65, b=30),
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


def render():

    (
        quality,
        eda,
        raw,
        coverage,
        groups,
        splits,
        inventory
    ) = load_preparation_data()

    total = quality["total_books"]

    final_descriptions = quality[
        "books_with_final_descriptions"
    ]

    original_descriptions = quality[
        "books_with_original_descriptions"
    ]

    group_values = groups.set_index(
        "metric"
    )["value"].to_dict()

    partition = splits[
        splits["dataset"].isin(["Training", "Testing"])
    ].copy()


    # ==================================================
    # HERO SECTION
    # ==================================================

    st.markdown(
        """
        <div class="bookiq-hero">
            <p>BOOKIQ · DATA ENGINEERING</p>
            <h1>From raw records to reliable data.</h1>
            <p>
                Discover how the original Book-Crossing
                datasets were filtered, enriched, validated
                and partitioned into a modeling-ready catalog.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original rating records",
        f'{eda["original_rating_records"]:,}'
    )

    c2.metric(
        "Final catalog ISBNs",
        f"{total:,}"
    )

    c3.metric(
        "Validated descriptions",
        f"{final_descriptions:,}"
    )

    c4.metric(
        "Leakage-aware groups",
        f'{group_values["Unique split groups"]:,}'
    )

    st.divider()


    # ==================================================
    # ORIGINAL DATASETS
    # ==================================================

    st.header("Original dataset inspection")

    st.markdown(
        "The project begins with three interconnected "
        "Book-Crossing datasets containing book metadata, "
        "reader ratings and user information."
    )

    cols = st.columns(len(raw))

    for col, (_, row) in zip(cols, raw.iterrows()):

        col.metric(
            str(row["Dataset"]) + " records",
            f'{int(row["Rows"]):,}'
        )

    st.dataframe(
        raw,
        hide_index=True,
        width="stretch",
        column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (raw).columns},
    )

    feedback = pd.DataFrame({
        "Feedback type": [
            "Explicit ratings",
            "Implicit feedback"
        ],
        "Records": [
            eda["explicit_rating_records"],
            eda["zero_rating_records"]
        ]
    })

    left, right = st.columns([1.1, 1])

    with left:

        fig = px.pie(
            feedback,
            names="Feedback type",
            values="Records",
            hole=0.62,
            title="Original feedback composition",
            color="Feedback type",
            color_discrete_map={
                "Explicit ratings": PRIMARY,
                "Implicit feedback": ACCENT
            }
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        show_chart(
            fig,
            "prep_feedback",
            390
        )

    with right:

        st.subheader("Why rating filtering matters")

        st.markdown(
            """
            - Explicit ratings range from 1 to 10.
            - Zero represents implicit feedback rather than
              a numerical satisfaction score.
            - Implicit feedback is excluded from the
              explicit mean-rating target.
            - Eligible ISBNs form the final analysis catalog.
            """
        )

        st.info(
            "The original feedback population is larger "
            "than the final eligible ISBN catalog. "
            "These counts represent different analytical units."
        )

    st.divider()


    # ==================================================
    # DATA PREPARATION PIPELINE
    # ==================================================

    st.header("Data preparation pipeline")

    pipeline_steps = [
        (
            "01",
            "Raw data inspection",
            "Inspect source datasets, missing values "
            "and duplicate records."
        ),
        (
            "02",
            "Rating filtering and aggregation",
            "Separate explicit ratings from implicit "
            "feedback and construct ISBN-level targets."
        ),
        (
            "03",
            "Catalog eligibility",
            "Establish the final population of eligible ISBNs."
        ),
        (
            "04",
            "Open Library enrichment",
            "Retrieve edition-level and work-level metadata."
        ),
        (
            "05",
            "Semantic and textual validation",
            "Assess identity consistency, description "
            "quality and textual eligibility."
        ),
        (
            "06",
            "Leakage-aware grouping",
            "Connect related ISBNs before partitioning."
        ),
        (
            "07",
            "Training and testing partition",
            "Create fixed group-aware datasets for modeling."
        )
    ]

    for number, title, description in pipeline_steps:

        with st.container(border=True):

            a, b = st.columns([1, 9])

            a.markdown(f"### {number}")

            b.markdown(f"**{title}**")
            b.caption(description)

    st.divider()


    # ==================================================
    # OPEN LIBRARY ENRICHMENT
    # ==================================================

    st.header("Open Library metadata enrichment")

    st.markdown(
        "External metadata supplements the original "
        "catalog with edition-level and work-level "
        "information. Eligibility checks reduce the "
        "risk of assigning unrelated metadata to an ISBN."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Edition metadata eligible",
        f'{quality["edition_metadata_eligible"]:,}'
    )

    c2.metric(
        "Work metadata eligible",
        f'{quality["work_metadata_eligible"]:,}'
    )

    c3.metric(
        "Any external metadata eligible",
        f'{quality["external_metadata_eligible"] / total:.2%}'
    )

    metadata = pd.DataFrame({
        "Metadata category": [
            "Edition metadata eligible",
            "Work metadata eligible",
            "Any external metadata eligible"
        ],
        "ISBNs": [
            quality["edition_metadata_eligible"],
            quality["work_metadata_eligible"],
            quality["external_metadata_eligible"]
        ]
    })

    fig = px.bar(
        metadata,
        x="ISBNs",
        y="Metadata category",
        orientation="h",
        text="ISBNs",
        title="Semantic metadata eligibility",
        color_discrete_sequence=[PRIMARY]
    )

    fig.update_traces(
        textposition="outside",
        texttemplate="%{text:,}",
        cliponaxis=False
    )

    fig.update_xaxes(
        range=[0, total * 1.15]
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    show_chart(
        fig,
        "prep_metadata_eligibility",
        340
    )

    st.caption(
        "Edition and work eligibility categories overlap. "
        "They must not be added together. Eligibility "
        "indicates acceptance under the project's validation "
        "rules, not independent verification of every field."
    )

    st.subheader("Original description coverage")

    fig = px.bar(
        coverage,
        x="isbn_count",
        y="description_source",
        orientation="h",
        text="isbn_count",
        title="Description availability before quality selection",
        labels={
            "isbn_count": "Number of ISBNs",
            "description_source": "Description source"
        },
        color_discrete_sequence=[SECONDARY]
    )

    fig.update_traces(
        textposition="outside",
        texttemplate="%{text:,}",
        cliponaxis=False
    )

    fig.update_xaxes(
        range=[0, total * 1.15]
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    show_chart(
        fig,
        "prep_original_coverage",
        380
    )

    st.caption(
        "Edition and work description counts overlap. "
        "At least one description and no description "
        "partition the complete eligible catalog."
    )

    st.divider()


    # ==================================================
    # DESCRIPTION QUALITY CONTROL
    # ==================================================

    st.header("Description quality and validation")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Records reviewed",
        f'{quality["description_records_reviewed"]:,}'
    )

    c2.metric(
        "Flagged records",
        f'{quality["flagged_description_records"]:,}'
    )

    c3.metric(
        "Eligible records",
        f'{quality["eligible_description_records"]:,}'
    )

    c4.metric(
        "Selected descriptions",
        f"{final_descriptions:,}"
    )

    before_pct = 100 * original_descriptions / total
    after_pct = 100 * final_descriptions / total

    quality_comparison = pd.DataFrame({
        "Stage": [
            "Original availability",
            "Final validated availability"
        ],
        "Available": [
            original_descriptions,
            final_descriptions
        ],
        "Unavailable": [
            total - original_descriptions,
            total - final_descriptions
        ]
    })

    fig = px.bar(
        quality_comparison,
        x="Stage",
        y=["Available", "Unavailable"],
        barmode="stack",
        title="Description coverage before and after validation",
        labels={
            "value": "Number of ISBNs",
            "variable": "Availability"
        },
        color_discrete_map={
            "Available": SECONDARY,
            "Unavailable": ACCENT
        }
    )

    fig.update_traces(
        texttemplate="%{y:,}",
        textposition="inside"
    )

    show_chart(
        fig,
        "prep_quality_comparison",
        420
    )

    left, right = st.columns(2)

    left.metric(
        "Original description coverage",
        f"{before_pct:.2f}%"
    )

    right.metric(
        "Final validated coverage",
        f"{after_pct:.2f}%",
        delta=f"{after_pct - before_pct:.2f} percentage points",
        delta_color="off"
    )

    st.info(
        f"{original_descriptions - final_descriptions} ISBNs "
        "lost description availability during quality "
        "selection, but remained in the modeling catalog."
    )

    with st.expander("Description validation methodology"):

        st.markdown(
            """
            - Evaluate metadata identity consistency.
            - Screen descriptions for textual quality.
            - Assess language and minimum usable length.
            - Review duplicate and suspicious content.
            - Screen for explicit rating-related patterns.
            - Prefer eligible work descriptions, with
              eligible edition descriptions as a fallback.
            - Retain ISBNs without usable descriptions.
            """
        )

        st.caption(
            "Flagged records are not necessarily rejected "
            "records. Multiple description records may "
            "correspond to the same ISBN. Automated "
            "screening cannot guarantee perfect text quality."
        )

    st.divider()


    # ==================================================
    # LEAKAGE-AWARE GROUPING
    # ==================================================

    st.header("Leakage-aware grouping")

    st.markdown(
        "Different ISBNs can represent related editions "
        "of the same book. Randomly separating such ISBNs "
        "could produce overly optimistic model evaluations."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Unique groups",
        f'{group_values["Unique split groups"]:,}'
    )

    c2.metric(
        "Singleton groups",
        f'{group_values["Singleton groups"]:,}'
    )

    c3.metric(
        "Multi-ISBN groups",
        f'{group_values["Multi-ISBN groups"]:,}'
    )

    c4.metric(
        "Largest group",
        f'{group_values["Largest group size"]:,} ISBNs'
    )

    multi_isbns = int(
        group_values["ISBNs in multi-ISBN groups"]
    )

    group_chart = pd.DataFrame({
        "Group membership": [
            "Singleton ISBNs",
            "ISBNs in multi-ISBN groups"
        ],
        "ISBNs": [
            total - multi_isbns,
            multi_isbns
        ]
    })

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            group_chart,
            names="Group membership",
            values="ISBNs",
            hole=0.62,
            title="ISBN group membership",
            color_discrete_sequence=[
                PRIMARY,
                SECONDARY
            ]
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        show_chart(
            fig,
            "prep_group_membership",
            390
        )

    with right:

        st.subheader("Grouping rules")

        st.markdown(
            """
            ISBNs are connected using:

            - Shared eligible Open Library work identifiers.
            - Identical normalized nonempty descriptions.
            - Matching normalized title-author combinations.

            Connected ISBNs remain together when constructing
            the training and testing partitions.
            """
        )

        st.caption(
            "These rules reduce known overlap risks but "
            "may miss paraphrased descriptions or other "
            "unrecognized relationships."
        )

    st.divider()


    # ==================================================
    # TRAINING AND TESTING PARTITION
    # ==================================================

    st.header("Training and testing partition")

    train = partition.loc[
        partition["dataset"] == "Training"
    ].iloc[0]

    test = partition.loc[
        partition["dataset"] == "Testing"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Training ISBNs",
        f'{int(train["isbn_count"]):,}'
    )

    c2.metric(
        "Testing ISBNs",
        f'{int(test["isbn_count"]):,}'
    )

    c3.metric(
        "Cross-validation folds",
        "5"
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            partition,
            names="dataset",
            values="isbn_count",
            hole=0.62,
            title="Fixed group-aware partition",
            color="dataset",
            color_discrete_map={
                "Training": PRIMARY,
                "Testing": SECONDARY
            }
        )

        fig.update_traces(
            textinfo="label+percent"
        )

        show_chart(
            fig,
            "prep_train_test",
            390
        )

    with right:

        fig = px.bar(
            partition,
            x="dataset",
            y=["with_description", "without_description"],
            barmode="stack",
            title="Description availability by partition",
            labels={
                "dataset": "Partition",
                "value": "Number of ISBNs",
                "variable": "Availability"
            },
            color_discrete_map={
                "with_description": SECONDARY,
                "without_description": ACCENT
            }
        )

        fig.update_traces(
            texttemplate="%{y:,}",
            textposition="inside"
        )

        show_chart(
            fig,
            "prep_partition_coverage",
            390
        )

    st.dataframe(
        splits,
        hide_index=True,
        width="stretch",
        column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (splits).columns},
    )

    st.caption(
        "The partition was constructed at the group level, "
        "so the realized ISBN proportions differ slightly "
        "from an exact 80/20 row-level split."
    )

    st.divider()


    # ==================================================
    # FEATURE ELIGIBILITY AND SAFEGUARDS
    # ==================================================

    st.header("Modeling safeguards")

    left, right = st.columns(2)

    with left:

        st.subheader("Target leakage prevention")

        st.markdown(
            """
            - Mean explicit rating is the prediction target.
            - Rating count and rating standard deviation
              are excluded from primary predictive features.
            - ISBNs and grouping identifiers are not
              predictive inputs.
            - Missing descriptions do not cause ISBN removal.
            """
        )

    with right:

        st.subheader("Evaluation integrity")

        st.markdown(
            """
            - Fixed group-aware training and testing sets.
            - Five-fold group-aware cross-validation.
            - Training-only fitting of learned transformations.
            - Fold-specific preprocessing during validation.
            - Held-out testing separated from model selection.
            """
        )

    with st.expander(
        "Explore the training metadata inventory"
    ):

        st.caption(
            "This inventory documents candidate features "
            "and excluded columns using the training population."
        )

        selected_inventory = st.selectbox(
            "Filter by feature eligibility",
            ["All columns"] + sorted(
                inventory["eligibility"]
                .dropna()
                .unique()
                .tolist()
            ),
            key="prep_inventory_filter"
        )

        display_inventory = inventory.copy()

        if selected_inventory != "All columns":

            display_inventory = display_inventory[
                display_inventory["eligibility"]
                == selected_inventory
            ]

        st.dataframe(
            display_inventory,
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (display_inventory).columns},
        )

    st.divider()

    st.success(
        f"The final modeling catalog preserves all "
        f"{total:,} eligible ISBNs, including "
        f'{quality["books_without_final_descriptions"]:,} '
        "without validated descriptions."
    )

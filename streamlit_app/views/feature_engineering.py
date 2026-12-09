from pathlib import Path
import json

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


APP_DIR = Path(__file__).resolve().parents[1]

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"

CATEGORY_COLORS = {
    "Structured": PRIMARY,
    "Text only": SECONDARY,
    "Combined": ACCENT
}


def asset_path(filename):

    for directory in [APP_DIR / "data", APP_DIR]:
        path = directory / filename

        if path.exists():
            return path

    raise FileNotFoundError(filename)


@st.cache_data
def load_feature_data():

    categorical = pd.read_csv(
        asset_path("categorical_diagnostics.csv")
    )

    inventory = pd.read_csv(
        asset_path("metadata_inventory.csv")
    )

    features = pd.read_csv(
        asset_path("feature_summary.csv")
    )

    vocabulary = pd.read_csv(
        asset_path("nlp_vocabulary.csv")
    )

    variance = pd.read_csv(
        asset_path("svd_variance.csv")
    )

    candidates = pd.read_csv(
        asset_path("svd_candidate_summary.csv")
    )

    with open(
        asset_path("project_summary.json"),
        encoding="utf-8"
    ) as f:
        summary = json.load(f)

    return (
        categorical,
        inventory,
        features,
        vocabulary,
        variance,
        candidates,
        summary
    )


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
        categorical,
        inventory,
        features,
        vocabulary,
        variance,
        candidates,
        summary
    ) = load_feature_data()

    selected_k = int(summary["svd_components"])

    selected_candidate = candidates.loc[
        candidates["components"] == selected_k
    ].iloc[0]

    selected_variance = selected_candidate[
        "independently_fitted_variance_percentage"
    ]

    selected_reduction = selected_candidate[
        "feature_reduction_percentage"
    ]

    # --------------------------------------------------
    # HERO
    # --------------------------------------------------

    st.markdown(
        """
        <div style="
            background: linear-gradient(
                120deg, #1E1B4B, #4338CA
            );
            padding: 42px;
            border-radius: 22px;
            margin-bottom: 25px;
            color: white;
        ">
            <p style="font-size: 16px;">
                BOOKIQ · FEATURE ENGINEERING & NLP
            </p>
            <h1 style="font-size: 38px; color: white;">
                Turning words into predictive signals.
            </h1>
            <p style="font-size: 17px; line-height: 1.8;">
                Explore how book metadata and natural language
                descriptions become numerical representations
                for machine learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Vocabulary terms",
        f"{len(vocabulary):,}"
    )

    c2.metric(
        "Feature representations",
        len(features)
    )

    c3.metric(
        "Selected SVD dimensions",
        selected_k
    )

    c4.metric(
        "Explained variance",
        f"{selected_variance:.2f}%"
    )

    st.divider()

    # --------------------------------------------------
    # STRUCTURED METADATA
    # --------------------------------------------------

    st.header("Structured metadata engineering")

    st.write(
        "Book-level metadata provides predictive information "
        "independently of the textual descriptions."
    )

    metadata_only = features.loc[
        features["feature_id"] == "F01"
    ].iloc[0]

    extended_metadata = features.loc[
        features["feature_id"] == "F02"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Metadata features",
        int(metadata_only["total_features"])
    )

    c2.metric(
        "Extended metadata features",
        int(extended_metadata["total_features"])
    )

    c3.metric(
        "Training ISBNs",
        f'{summary["training_books"]:,}'
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Numerical features")

        st.markdown("""
        - Publication year.
        - Title length characteristics.
        - Missing-value handling.
        - Numerical feature scaling.
        """)

    with right:

        st.subheader("Categorical features")

        st.markdown("""
        - Book author.
        - Publisher.
        - Rare-category handling.
        - One-hot encoding.
        """)

    st.info(
        "Extended metadata adds description-related auxiliary "
        "features, allowing textual content to be compared "
        "against a stronger structured baseline."
    )

    st.subheader("Categorical feature diagnostics")

    categorical_plot = categorical.melt(
        id_vars="column",
        value_vars=[
            "unique_categories",
            "singleton_categories",
            "categories_with_at_least_5_records"
        ],
        var_name="Diagnostic",
        value_name="Count"
    )

    categorical_plot["Diagnostic"] = (
        categorical_plot["Diagnostic"].map({
            "unique_categories": "Unique categories",
            "singleton_categories": "Singleton categories",
            "categories_with_at_least_5_records":
                "Categories with at least 5 records"
        })
    )

    fig = px.bar(
        categorical_plot,
        x="column",
        y="Count",
        color="Diagnostic",
        barmode="group",
        text_auto=True,
        color_discrete_sequence=[
            PRIMARY, SECONDARY, ACCENT
        ],
        title="Training categorical cardinality",
        labels={"column": "Metadata field"}
    )

    show_chart(fig, "fe_categorical")

    st.caption(
        "The diagnostic categories overlap. Singleton and "
        "frequent categories are subsets of unique categories."
    )

    with st.expander("Explore categorical diagnostics"):

        st.dataframe(
            categorical,
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (categorical).columns},
        )

    with st.expander("Explore metadata feature inventory"):

        eligibility = st.selectbox(
            "Feature eligibility",
            ["All columns"] +
            sorted(inventory["eligibility"].unique().tolist()),
            key="fe_inventory_filter"
        )

        filtered = inventory

        if eligibility != "All columns":

            filtered = inventory[
                inventory["eligibility"] == eligibility
            ]

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (filtered).columns},
        )

    st.divider()

    # --------------------------------------------------
    # TEXT PREPROCESSING
    # --------------------------------------------------

    st.header("Natural language preprocessing")

    st.write(
        "Validated descriptions are transformed into "
        "consistent token sequences before vectorization."
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Books with validated descriptions",
        f'{summary["books_with_descriptions"]:,}'
    )

    c2.metric(
        "Books without descriptions",
        f'{summary["books_without_descriptions"]:,}'
    )

    steps = [
        (
            "01",
            "Unicode normalization",
            "Normalize Unicode text and letter case."
        ),
        (
            "02",
            "Contraction handling",
            "Standardize apostrophes and expand selected "
            "negative contractions."
        ),
        (
            "03",
            "Tokenization",
            "Extract Unicode letter and digit sequences."
        ),
        (
            "04",
            "Stopword removal",
            "Remove common English stopwords while "
            "preserving selected negation words."
        ),
        (
            "05",
            "Vocabulary construction",
            "Learn the vocabulary using training descriptions."
        )
    ]

    for number, title, description in steps:

        with st.container(border=True):

            a, b = st.columns([1, 8])

            a.subheader(number)
            b.markdown(f"**{title}**")
            b.caption(description)

    with st.expander("Text preprocessing design decisions"):

        st.markdown("""
        - Unicode NFKC normalization and case folding.
        - Unigram token representation.
        - Selected negation words are preserved.
        - Stemming and lemmatization are not applied.
        - Missing descriptions produce empty token sequences.
        - Vocabulary learning is restricted to training data.
        """)

    st.divider()

    # --------------------------------------------------
    # BAG OF WORDS AND TF-IDF
    # --------------------------------------------------

    st.header("Bag-of-Words and TF-IDF")

    left, right = st.columns(2)

    with left:

        st.subheader("Bag-of-Words")

        st.write(
            "Represents each description using the frequency "
            "of vocabulary terms."
        )

        st.latex(
            r"X_{d,t}=\mathrm{count}(t,d)"
        )

    with right:

        st.subheader("TF-IDF")

        st.write(
            "Weights terms according to their frequency "
            "and inverse document frequency."
        )

        st.latex(
            r"\mathrm{idf}(t)=\log"
            r"\left(\frac{1+N}{1+\mathrm{df}(t)}\right)+1"
        )

        st.caption(
            "Smoothed IDF followed by L2 normalization."
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Vocabulary size",
        f"{len(vocabulary):,}"
    )

    c2.metric(
        "Minimum IDF",
        f'{vocabulary["idf"].min():.3f}'
    )

    c3.metric(
        "Maximum IDF",
        f'{vocabulary["idf"].max():.3f}'
    )

    st.subheader("Interactive vocabulary explorer")

    metric_options = {
        "Total word frequency": "total_frequency",
        "Document frequency": "document_frequency",
        "Inverse document frequency": "idf",
        "Total TF-IDF weight": "total_tfidf_weight",
        "Mean TF-IDF weight": "mean_tfidf_weight"
    }

    left, right = st.columns(2)

    with left:

        metric_label = st.selectbox(
            "Rank terms by",
            list(metric_options),
            key="fe_vocab_metric"
        )

    with right:

        top_n = st.slider(
            "Number of terms",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key="fe_vocab_top_n"
        )

    metric = metric_options[metric_label]

    ranked = vocabulary.nlargest(
        top_n, metric
    ).sort_values(metric)

    fig = px.bar(
        ranked,
        x=metric,
        y="term",
        orientation="h",
        color_discrete_sequence=[PRIMARY],
        title=f"Top {top_n} terms by {metric_label.lower()}",
        labels={
            metric: metric_label,
            "term": "Vocabulary term"
        },
        hover_data=[
            "total_frequency",
            "document_frequency",
            "idf"
        ]
    )

    show_chart(
        fig,
        "fe_vocabulary",
        height=max(420, top_n * 24)
    )

    search = st.text_input(
        "Search the training vocabulary",
        placeholder="Try love, mystery or family",
        key="fe_vocab_search"
    )

    filtered_vocabulary = vocabulary

    if search.strip():

        filtered_vocabulary = vocabulary[
            vocabulary["term"].astype(str).str.contains(
                search.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    st.caption(
        f"{len(filtered_vocabulary):,} matching vocabulary terms"
    )

    st.dataframe(
        filtered_vocabulary.sort_values(
            metric,
            ascending=False
        ),
        width="stretch",
        hide_index=True,
        height=300,
        column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (filtered_vocabulary.sort_values(
            metric,
            ascending=False
        )).columns},
    )

    st.subheader("Inverse document frequency distribution")

    fig = px.histogram(
        vocabulary,
        x="idf",
        nbins=30,
        color_discrete_sequence=[SECONDARY],
        title="Training vocabulary IDF distribution",
        labels={"idf": "Inverse document frequency"}
    )

    show_chart(fig, "fe_idf_distribution")

    st.caption(
        "Higher IDF indicates lower document frequency, "
        "not necessarily greater predictive importance."
    )

    st.warning(
        "The frequent single-character token 's' may reflect "
        "apostrophe or possessive tokenization. The original "
        "vocabulary is retained to preserve consistency with "
        "the evaluated models."
    )

    st.divider()

    # --------------------------------------------------
    # TRUNCATED SVD
    # --------------------------------------------------

    st.header("Truncated SVD dimensionality reduction")

    st.write(
        "Truncated SVD projects high-dimensional TF-IDF "
        "representations into lower-dimensional latent features."
    )

    st.latex(
        r"X \approx U_k\Sigma_kV_k^\top"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original text dimensions",
        f"{len(vocabulary):,}"
    )

    c2.metric(
        "Selected dimensions",
        selected_k
    )

    c3.metric(
        "Dimensionality reduction",
        f"{selected_reduction:.0f}%"
    )

    variance_plot = variance.copy()

    variance_plot["Cumulative variance (%)"] = (
        variance_plot["cumulative_explained_variance"] * 100
    )

    fig = px.line(
        variance_plot,
        x="component",
        y="Cumulative variance (%)",
        title="Cumulative explained variance",
        color_discrete_sequence=[PRIMARY],
        labels={"component": "Number of components"}
    )

    fig.update_traces(line=dict(width=3))

    for k in candidates["components"]:

        fig.add_vline(
            x=int(k),
            line_dash="dash",
            line_color=SECONDARY,
            opacity=0.55
        )

    show_chart(fig, "fe_svd_variance", height=430)

    st.subheader("Compare SVD candidates")

    available_k = candidates["components"].astype(int).tolist()

    chosen_k = st.select_slider(
        "Explore number of components",
        options=available_k,
        value=selected_k,
        key="fe_svd_candidate"
    )

    candidate = candidates.loc[
        candidates["components"] == chosen_k
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Components", chosen_k)

    c2.metric(
        "Explained variance",
        f'{candidate["independently_fitted_variance_percentage"]:.2f}%'
    )

    c3.metric(
        "Feature reduction",
        f'{candidate["feature_reduction_percentage"]:.0f}%'
    )

    c4.metric(
        "Training matrix memory",
        f'{candidate["training_memory_MB"]:.3f} MiB'
    )

    fig = px.bar(
        candidates,
        x="components",
        y="independently_fitted_variance_percentage",
        text_auto=".2f",
        color_discrete_sequence=[SECONDARY],
        title="Independently fitted SVD candidates",
        labels={
            "components": "SVD components",
            "independently_fitted_variance_percentage":
                "Explained variance (%)"
        }
    )

    fig.update_xaxes(type="category")

    show_chart(fig, "fe_svd_candidates")

    with st.expander("Full SVD candidate comparison"):

        st.dataframe(
            candidates,
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (candidates).columns},
        )

    st.caption(
        "The cumulative curve comes from the exploratory "
        "300-component fit. Independently fitted candidates "
        "can produce slightly different variance estimates."
    )

    st.info(
        "The component selector explores saved diagnostics "
        "only. It does not change or retrain the deployed model."
    )

    st.divider()

    # --------------------------------------------------
    # FEATURE REPRESENTATION COMPARISON
    # --------------------------------------------------

    st.header("Feature representation laboratory")

    st.write(
        "Compare the dimensionality, sparsity and memory "
        "requirements of all exported feature matrices."
    )

    selected_categories = st.multiselect(
        "Feature categories",
        options=features["category"].unique().tolist(),
        default=features["category"].unique().tolist(),
        key="fe_feature_categories"
    )

    comparison = features[
        features["category"].isin(selected_categories)
    ].copy()

    comparison["Feature"] = (
        comparison["feature_id"] + " · " +
        comparison["representation"]
    )

    if comparison.empty:

        st.info(
            "Select at least one feature category."
        )

    else:

        comparison_options = {
            "Total feature dimensions": "total_features",
            "Training sparsity (%)":
                "training_sparsity_percentage",
            "Training matrix memory (MiB)":
                "training_memory_MB"
        }

        selected_metric = st.selectbox(
            "Comparison metric",
            list(comparison_options),
            key="fe_comparison_metric"
        )

        metric_column = comparison_options[
            selected_metric
        ]

        fig = px.bar(
            comparison.sort_values(metric_column),
            x=metric_column,
            y="Feature",
            color="category",
            orientation="h",
            color_discrete_map=CATEGORY_COLORS,
            text_auto=".3g",
            title=selected_metric,
            labels={metric_column: selected_metric}
        )

        show_chart(
            fig,
            "fe_feature_comparison",
            height=max(420, len(comparison) * 42)
        )

        st.dataframe(
            comparison.drop(columns="Feature"),
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (comparison.drop(columns="Feature")).columns},
        )

    st.caption(
        "Sparsity measures the percentage of zero-valued "
        "matrix entries. Memory values describe the stored "
        "training matrices, not total application memory."
    )

    st.warning(
        "Lower dimensionality does not guarantee lower memory "
        "consumption. Dense SVD representations may require "
        "more storage than highly sparse TF-IDF matrices."
    )

    st.divider()

    # --------------------------------------------------
    # SELECTED REPRESENTATION
    # --------------------------------------------------

    st.header("Selected predictive feature configuration")

    combined = features.loc[
        (features["category"] == "Combined") &
        (features["textual_features"] == selected_k)
    ].iloc[0]

    structured_count = int(combined["structured_features"])
    textual_count = int(combined["textual_features"])
    total_count = int(combined["total_features"])

    c1, c2, c3 = st.columns(3)

    c1.metric("Structured features", structured_count)
    c2.metric("Latent text features", textual_count)
    c3.metric("Combined features", total_count)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Structured metadata",
            x=[structured_count],
            y=["Selected representation"],
            orientation="h",
            marker_color=PRIMARY,
            text=[structured_count],
            textposition="inside"
        )
    )

    fig.add_trace(
        go.Bar(
            name="SVD text features",
            x=[textual_count],
            y=["Selected representation"],
            orientation="h",
            marker_color=SECONDARY,
            text=[textual_count],
            textposition="inside"
        )
    )

    fig.update_layout(
        barmode="stack",
        title="Combined feature composition",
        xaxis_title="Number of features"
    )

    show_chart(fig, "fe_selected_features", height=260)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected experiment",
        summary["selected_experiment"]
    )

    c2.metric(
        "Predictive model",
        summary["selected_model"]
    )

    c3.metric(
        "Ridge alpha",
        summary["ridge_alpha"]
    )

    st.caption(
        "Displayed feature dimensions describe the exported "
        "full-training representation. Fold-specific feature "
        "dimensions may differ during cross-validation."
    )

    st.divider()

    # --------------------------------------------------
    # METHODOLOGICAL SAFEGUARDS
    # --------------------------------------------------

    st.header("Feature engineering safeguards")

    left, right = st.columns(2)

    with left:

        st.subheader("Leakage prevention")

        st.markdown("""
        - Training-only vocabulary learning.
        - Training-only IDF estimation.
        - Training-only SVD fitting.
        - Fold-specific learned transformations.
        - Group-aware cross-validation.
        - Exclusion of rating-derived predictors.
        """)

    with right:

        st.subheader("Methodological limitations")

        st.markdown("""
        - Unigrams do not preserve complete word order.
        - Rare terms may be excluded from the vocabulary.
        - Some tokenization artifacts remain.
        - SVD components are less directly interpretable.
        - Missing descriptions contain no lexical signal.
        - Explained variance is not predictive accuracy.
        """)

    st.success(
        f'All {summary["total_books"]:,} eligible ISBNs '
        "are preserved across the predictive feature "
        "representations."
    )


    st.divider()

    # --------------------------------------------------
    # DOWNLOADABLE ANALYTICAL RESULTS
    # --------------------------------------------------

    st.header("Download feature engineering results")

    st.caption(
        "Export the complete analytical datasets used "
        "throughout this page. Downloads contain the full "
        "exported results rather than the currently "
        "filtered table."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Training vocabulary")

        st.caption(
            "Vocabulary terms, word frequencies, "
            "document frequencies and TF-IDF statistics."
        )

        st.download_button(
            label="Download vocabulary CSV",
            data=asset_path("nlp_vocabulary.csv").read_bytes(),
            file_name="bookiq_nlp_vocabulary.csv",
            mime="text/csv",
            key="fe_download_vocabulary",
            width="stretch"
        )

        st.subheader("SVD explained variance")

        st.caption(
            "Component-level explained variance and "
            "cumulative dimensionality reduction results."
        )

        st.download_button(
            label="Download SVD variance CSV",
            data=asset_path("svd_variance.csv").read_bytes(),
            file_name="bookiq_svd_variance.csv",
            mime="text/csv",
            key="fe_download_svd_variance",
            width="stretch"
        )

    with right:

        st.subheader("Feature representations")

        st.caption(
            "Structured and textual feature dimensions, "
            "matrix sparsity and memory requirements."
        )

        st.download_button(
            label="Download feature summary CSV",
            data=asset_path("feature_summary.csv").read_bytes(),
            file_name="bookiq_feature_summary.csv",
            mime="text/csv",
            key="fe_download_feature_summary",
            width="stretch"
        )

        st.subheader("SVD candidate comparison")

        st.caption(
            "Comparison of 100, 200 and 300 component "
            "representations."
        )

        st.download_button(
            label="Download SVD candidates CSV",
            data=asset_path(
                "svd_candidate_summary.csv"
            ).read_bytes(),
            file_name="bookiq_svd_candidates.csv",
            mime="text/csv",
            key="fe_download_svd_candidates",
            width="stretch"
        )

    st.info(
        "These files contain exported analytical results "
        "and do not require model retraining."
    )


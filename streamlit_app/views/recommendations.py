
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"


# ============================================================
# DATA LOADING
# ============================================================

def boolean_mask(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )


@st.cache_data(show_spinner=False)
def load_recommendation_data():

    catalog = pd.read_csv(
        DATA_DIR / "book_catalog.csv",
        dtype={"isbn": str, "split_group": str},
    )

    index = pd.read_csv(
        DATA_DIR / "recommendation_index.csv",
        dtype={"isbn": str},
    )

    evaluation = pd.read_csv(
        DATA_DIR / "recommendation_evaluation.csv",
        dtype={"query_isbn": str},
    )

    similarity = np.load(
        DATA_DIR / "cosine_similarity.npy",
        allow_pickle=False,
    )

    with open(
        DATA_DIR / "project_summary.json",
        encoding="utf-8",
    ) as f:
        summary = json.load(f)

    index["usable_vector"] = boolean_mask(
        index["usable_vector"]
    )

    catalog["recommendation_eligible"] = boolean_mask(
        catalog["recommendation_eligible"]
    )

    assert catalog["isbn"].is_unique
    assert index["isbn"].is_unique
    assert index["matrix_index"].is_unique

    assert similarity.shape == (
        len(index), len(index)
    )

    assert set(index["matrix_index"]) == set(
        range(len(index))
    )

    assert np.isfinite(similarity).all()

    eligible = catalog.merge(
        index,
        on="isbn",
        how="inner",
        validate="one_to_one",
    )

    eligible = eligible[
        eligible["usable_vector"]
        & eligible["recommendation_eligible"]
    ].copy()

    return catalog, eligible, evaluation, similarity, summary


# ============================================================
# RECOMMENDATION ENGINE
# ============================================================

def get_recommendations(
    query_isbn,
    eligible,
    similarity,
    top_k=5,
    min_similarity=0.0,
):

    query = eligible.loc[
        eligible["isbn"] == query_isbn
    ]

    if query.empty:
        return pd.DataFrame()

    query = query.iloc[0]

    query_index = int(query["matrix_index"])
    query_group = query["split_group"]

    candidates = eligible.loc[
        eligible["isbn"] != query_isbn
    ].copy()

    # Exclude other editions in the same connected group.
    if pd.notna(query_group):
        candidates = candidates.loc[
            candidates["split_group"] != query_group
        ].copy()

    matrix_positions = (
        candidates["matrix_index"]
        .astype(int)
        .to_numpy()
    )

    candidates["similarity_score"] = similarity[
        query_index,
        matrix_positions,
    ]

    candidates = candidates.loc[
        np.isfinite(candidates["similarity_score"])
        & (candidates["similarity_score"] > 0)
        & (
            candidates["similarity_score"]
            >= min_similarity
        )
    ]

    candidates = candidates.sort_values(
        ["similarity_score", "isbn"],
        ascending=[False, True],
    )

    # Retain the highest-ranked edition from each known group.
    known = candidates[
        candidates["split_group"].notna()
    ].drop_duplicates("split_group", keep="first")

    unknown = candidates[
        candidates["split_group"].isna()
    ]

    candidates = pd.concat(
        [known, unknown],
        ignore_index=True,
    )

    candidates = (
        candidates.sort_values(
            ["similarity_score", "isbn"],
            ascending=[False, True],
        )
        .head(top_k)
        .reset_index(drop=True)
    )

    candidates.insert(
        0,
        "rank",
        np.arange(1, len(candidates) + 1),
    )

    return candidates


# ============================================================
# REUSABLE DISPLAY FUNCTIONS
# ============================================================

def display_value(value, default="Unavailable"):

    if pd.isna(value):
        return default

    value = str(value).strip()

    return value if value else default


def rating_text(value):

    if pd.isna(value):
        return "N/A"

    return f"{float(value):.2f}/10"


def year_text(value):

    if pd.isna(value):
        return "Unknown"

    try:
        year = int(float(value))
        return str(year) if year > 0 else "Unknown"
    except (ValueError, TypeError):
        return "Unknown"


def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        height=height,
        margin=dict(l=20, r=25, t=65, b=30),
        title_font=dict(size=18),
    )

    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.15)"
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.15)"
    )

    return fig


def show_book_details(book):

    st.markdown(
        f"**Author:** {display_value(book['author'])}"
    )

    st.markdown(
        f"**Publisher:** {display_value(book['publisher'])}"
    )

    st.markdown(
        f"**Publication year:** {year_text(book['year'])}"
    )

    st.caption(f"ISBN: {book['isbn']}")

    description = display_value(
        book["final_description"],
        "No validated description is available.",
    )

    with st.expander("Book description"):
        st.write(description)


# ============================================================
# MAIN PAGE
# ============================================================

def render():

    catalog, eligible, evaluation, similarity, summary = (
        load_recommendation_data()
    )

    # Hero section
    st.markdown(
        """
        <div style="
            background:linear-gradient(
                115deg,#1E2852,#4338CA
            );
            border:1px solid rgba(148,163,184,0.20);
            border-radius:22px;
            padding:44px;
            margin-bottom:30px;
        ">
            <p style="
                font-size:13px;
                color:#E2E8F0;
                margin-bottom:25px;
            ">
                BOOKIQ · INTELLIGENT DISCOVERY
            </p>
            <h1 style="
                color:white;
                font-size:42px;
                margin-bottom:20px;
            ">
                Find your next favorite book.
            </h1>
            <p style="
                color:#E2E8F0;
                font-size:18px;
                line-height:1.7;
            ">
                Discover related books through natural
                language processing, TF-IDF representations
                and content-based similarity.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ========================================================
    # SYSTEM OVERVIEW
    # ========================================================

    st.header("Recommendation system overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Eligible books",
        f"{len(eligible):,}",
    )

    c2.metric(
        "Query success",
        f"{summary['recommendation_query_success_pct']:.1f}%",
    )

    c3.metric(
        "Top-5 availability",
        f"{summary['full_top_5_availability_pct']:.1f}%",
    )

    c4.metric(
        "Eligible catalog coverage",
        f"{summary['eligible_catalog_coverage_pct']:.1f}%",
    )

    st.caption(
        "Metrics describe the previously evaluated "
        "recommendation configuration. They measure "
        "functional retrieval, not verified user satisfaction."
    )

    st.divider()

    # ========================================================
    # INTERACTIVE SEARCH
    # ========================================================

    st.header("Discover similar books")

    search = st.text_input(
        "Search for a book",
        placeholder="Enter a title, author or ISBN...",
        key="recommendation_search",
    ).strip()

    searchable = catalog.copy()

    if search:

        mask = pd.Series(
            False,
            index=searchable.index,
        )

        for column in ["title", "author", "isbn"]:

            mask |= (
                searchable[column]
                .fillna("")
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    regex=False,
                )
            )

        searchable = searchable.loc[mask]

    searchable = searchable.sort_values(
        ["title", "isbn"]
    )

    st.caption(
        f"{len(searchable):,} matching catalog books"
    )

    if searchable.empty:

        st.warning(
            "No matching books were found. "
            "Try another title, author or ISBN."
        )

    else:

        labels = {
            row["isbn"]: (
                f"{display_value(row['title'])} — "
                f"{display_value(row['author'])} "
                f"({row['isbn']})"
            )
            for _, row in searchable.iterrows()
        }

        query_isbn = st.selectbox(
            "Select a book",
            options=searchable["isbn"].tolist(),
            format_func=lambda isbn: labels[isbn],
            key="recommendation_query_isbn",
        )

        query_book = catalog.loc[
            catalog["isbn"] == query_isbn
        ].iloc[0]

        st.subheader("Selected book")

        with st.container(border=True):

            left, right = st.columns([2, 1])

            with left:

                st.subheader(
                    display_value(query_book["title"])
                )

                show_book_details(query_book)

            with right:

                st.metric(
                    "Observed rating",
                    rating_text(query_book["mean_rating"]),
                )

                st.metric(
                    "Predicted rating",
                    rating_text(query_book["predicted_rating"]),
                )

                st.caption(
                    "Prediction type: "
                    + display_value(
                        query_book["prediction_type"]
                    )
                )

        eligible_isbns = set(eligible["isbn"])

        if query_isbn not in eligible_isbns:

            st.warning(
                "This book does not have a usable validated "
                "text representation. Content-based "
                "recommendations are unavailable."
            )

        else:

            st.subheader("Recommendation preferences")

            c1, c2 = st.columns(2)

            top_k = c1.slider(
                "Number of recommendations",
                min_value=3,
                max_value=10,
                value=5,
                key="recommendation_count",
            )

            min_similarity = c2.slider(
                "Minimum cosine similarity",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key="recommendation_min_similarity",
            )

            st.caption(
                "Results update automatically. The selected "
                "book and its connected editions are excluded. "
                "At most one result per known connected group "
                "is returned."
            )

            results = get_recommendations(
                query_isbn=query_isbn,
                eligible=eligible,
                similarity=similarity,
                top_k=top_k,
                min_similarity=min_similarity,
            )

            st.divider()

            st.header("Recommended for you")

            if results.empty:

                st.info(
                    "No recommendations satisfy the selected "
                    "similarity threshold. Try lowering it."
                )

            else:

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Recommendations returned",
                    len(results),
                )

                m2.metric(
                    "Highest similarity",
                    f"{results['similarity_score'].max():.4f}",
                )

                m3.metric(
                    "Mean similarity",
                    f"{results['similarity_score'].mean():.4f}",
                )

                if len(results) < top_k:

                    st.info(
                        f"{len(results)} of {top_k} requested "
                        "recommendations satisfy the filters."
                    )

                for _, book in results.iterrows():

                    with st.container(border=True):

                        left, right = st.columns([3, 1])

                        with left:

                            st.subheader(
                                f"#{int(book['rank'])} — "
                                f"{display_value(book['title'])}"
                            )

                            show_book_details(book)

                        with right:

                            score = float(
                                book["similarity_score"]
                            )

                            st.metric(
                                "Cosine similarity",
                                f"{score:.4f}",
                            )

                            st.progress(
                                float(np.clip(score, 0, 1))
                            )

                            st.metric(
                                "Observed rating",
                                rating_text(book["mean_rating"]),
                            )

                            st.metric(
                                "Predicted rating",
                                rating_text(
                                    book["predicted_rating"]
                                ),
                            )

                            st.caption(
                                display_value(
                                    book["prediction_type"]
                                )
                            )

                # ============================================
                # SIMILARITY VISUALIZATION
                # ============================================

                st.subheader("Recommendation similarity")

                chart_data = results.copy()

                chart_data["book_label"] = (
                    chart_data["rank"].astype(str)
                    + ". "
                    + chart_data["title"].astype(str)
                )

                fig = px.bar(
                    chart_data.sort_values(
                        "similarity_score"
                    ),
                    x="similarity_score",
                    y="book_label",
                    orientation="h",
                    title="Similarity scores of recommended books",
                    text="similarity_score",
                    hover_data=[
                        "author",
                        "mean_rating",
                        "predicted_rating",
                    ],
                    color_discrete_sequence=[SECONDARY],
                    labels={
                        "similarity_score": "Cosine similarity",
                        "book_label": "Recommended book",
                    },
                )

                fig.update_traces(
                    texttemplate="%{text:.4f}",
                    textposition="outside",
                    cliponaxis=False,
                )

                fig.update_xaxes(
                    range=[
                        0,
                        min(
                            1.10,
                            max(
                                0.10,
                                float(
                                    results["similarity_score"].max()
                                ) * 1.20,
                            ),
                        ),
                    ]
                )

                st.plotly_chart(
                    style_chart(
                        fig,
                        height=max(350, len(results) * 65),
                    ),
                    width="stretch",
                    key="recommendation_similarity_chart",
                )

                st.caption(
                    "Cosine similarity measures textual "
                    "relatedness. A score of 0.30 does not "
                    "mean a 30% probability of liking a book."
                )

                # ============================================
                # EXPORT
                # ============================================

                export_columns = [
                    "rank",
                    "isbn",
                    "title",
                    "author",
                    "year",
                    "publisher",
                    "similarity_score",
                    "mean_rating",
                    "predicted_rating",
                    "prediction_type",
                ]

                st.download_button(
                    "Download recommendations",
                    data=results[
                        export_columns
                    ].to_csv(index=False).encode("utf-8"),
                    file_name=(
                        f"bookiq_recommendations_"
                        f"{query_isbn}.csv"
                    ),
                    mime="text/csv",
                )

    st.divider()

    # ========================================================
    # RECOMMENDATION EVALUATION
    # ========================================================

    st.header("Recommendation system evaluation")

    st.caption(
        "The following results come from the original "
        "offline recommendation evaluation, independently "
        "of the interactive filters above."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Mean top-1 similarity",
        f"{summary['mean_top_1_similarity']:.4f}",
    )

    c2.metric(
        "Mean top-5 similarity",
        f"{summary['mean_top_5_similarity']:.4f}",
    )

    c3.metric(
        "Connected-group coverage",
        f"{summary['connected_group_coverage_pct']:.1f}%",
    )

    comparison = pd.DataFrame({
        "Comparison": [
            "All distinct-group pairs",
            "Mean top-5 similarity",
            "Mean top-1 similarity",
        ],
        "Similarity": [
            summary["overall_pair_similarity"],
            summary["mean_top_5_similarity"],
            summary["mean_top_1_similarity"],
        ],
    })

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            comparison,
            x="Comparison",
            y="Similarity",
            color="Comparison",
            text="Similarity",
            title="Similarity comparison",
            color_discrete_sequence=[
                PRIMARY,
                SECONDARY,
                ACCENT,
            ],
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside",
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig),
            width="stretch",
            key="recommendation_evaluation_comparison",
        )

    with right:

        fig = px.histogram(
            evaluation,
            x="top_1_similarity",
            nbins=25,
            title="Distribution of top-1 similarity",
            color_discrete_sequence=[PRIMARY],
            labels={
                "top_1_similarity": "Top-1 cosine similarity"
            },
        )

        fig.update_yaxes(title="Number of queries")

        st.plotly_chart(
            style_chart(fig),
            width="stretch",
            key="recommendation_evaluation_histogram",
        )

    with st.expander("Explore offline evaluation results"):

        st.dataframe(
            evaluation,
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (evaluation).columns},
        )

        st.download_button(
            "Download evaluation results",
            data=evaluation.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="bookiq_recommendation_evaluation.csv",
            mime="text/csv",
        )

    st.divider()

    # ========================================================
    # METHODOLOGY
    # ========================================================

    st.header("How recommendations work")

    columns = st.columns(4)

    stages = [
        ("01", "Validated descriptions"),
        ("02", "TF-IDF representation"),
        ("03", "Cosine similarity"),
        ("04", "Ranked recommendations"),
    ]

    for column, (number, label) in zip(columns, stages):

        with column:
            st.subheader(number)
            st.markdown(f"**{label}**")

    with st.expander(
        "Understanding content-based recommendations",
        expanded=True,
    ):

        st.write(
            "BookIQ represents validated book descriptions "
            "using TF-IDF features. Cosine similarity compares "
            "the direction of these textual feature vectors "
            "to identify related books."
        )

        st.latex(
            r"\cos(\theta)=\frac{A\cdot B}"
            r"{\|A\|\|B\|}"
        )

        st.write(
            "Recommendations are ranked by content similarity, "
            "not observed or predicted ratings. Connected "
            "editions are excluded to reduce redundant results."
        )

    st.info(
        "BookIQ provides content-based discovery rather "
        "than personalized recommendations. It does not "
        "use an individual reader's interaction history."
    )

    st.warning(
        "High textual similarity does not guarantee "
        "recommendation relevance or reader satisfaction. "
        "No independent human relevance judgments are "
        "available for this evaluation."
    )


# Compatibility with the application navigation.
show = render
show_page = render
render_page = render
render_recommendations = render
show_recommendations = render
recommendations_page = render
main = render


from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"


@st.cache_data
def load_eda_data():

    books = pd.read_csv(
        DATA_DIR / "book_eda.csv",
        dtype={"isbn": str}
    )

    ratings = pd.read_csv(
        DATA_DIR / "rating_distribution.csv"
    )

    return books, ratings


def style_chart(fig, height=380):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#E5E7EB",
            size=13
        ),
        height=height,
        margin=dict(l=20, r=25, t=60, b=30),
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

    return fig


def show_chart(fig, key, height=380):

    st.plotly_chart(
        style_chart(fig, height),
        width="stretch",
        key=key
    )


def render():

    books, ratings = load_eda_data()

    books = books.copy()

    numeric_columns = [
        "year",
        "mean_rating",
        "explicit_rating_count",
        "rating_std",
        "final_description_word_count"
    ]

    for column in numeric_columns:
        books[column] = pd.to_numeric(
            books[column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    has_description = (
        books["has_final_description"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0"])
    )

    books["description_availability"] = np.where(
        has_description,
        "Available",
        "Unavailable"
    )

    total_books = len(books)
    description_count = int(has_description.sum())
    coverage = 100 * description_count / total_books

    # ==================================================
    # HERO SECTION
    # ==================================================

    st.markdown(
        """
        <div style="
            background:linear-gradient(
                120deg,#202650,#4338CA
            );
            padding:48px;
            border-radius:24px;
            border:1px solid rgba(255,255,255,0.12);
            margin-bottom:35px;
            color:white;
        ">
            <p style="font-size:14px;">
                BOOKIQ · DATA INTELLIGENCE
            </p>
            <h1 style="font-size:40px;color:white;">
                Understanding the story behind the data.
            </h1>
            <p style="font-size:18px;color:#E0E7FF;">
                Explore book ratings, publication trends,
                catalog composition and textual coverage.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ==================================================
    # DATASET OVERVIEW
    # ==================================================

    st.header("Dataset overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Catalog ISBNs",
        f"{total_books:,}"
    )

    c2.metric(
        "Mean book rating",
        f"{books['mean_rating'].mean():.2f}/10"
    )

    c3.metric(
        "Validated descriptions",
        f"{description_count:,}"
    )

    c4.metric(
        "Description coverage",
        f"{coverage:.1f}%"
    )

    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Explicit ratings",
        f"{books['explicit_rating_count'].sum():,.0f}"
    )

    c6.metric(
        "Unique authors",
        f"{books['author'].nunique():,}"
    )

    c7.metric(
        "Unique publishers",
        f"{books['publisher'].nunique():,}"
    )

    c8.metric(
        "Median ratings per ISBN",
        f"{books['explicit_rating_count'].median():.0f}"
    )

    st.caption(
        "Catalog metrics describe the final analytical "
        "population. Each row represents one ISBN. "
        "The mean book rating gives equal weight to each ISBN."
    )

    st.divider()

    # ==================================================
    # RATING DISTRIBUTION
    # ==================================================

    st.header("Understanding book ratings")

    st.subheader("Explicit rating distribution")

    # Separate implicit feedback from explicit ratings
    rating_values = pd.to_numeric(
        ratings["rating"], errors="raise"
    )

    explicit_ratings = ratings[
        rating_values.isin(range(1, 11))
    ].copy()

    explicit_ratings["rating"] = pd.to_numeric(
        explicit_ratings["rating"]
    )

    explicit_ratings = explicit_ratings.sort_values("rating")

    explicit_total = int(
        explicit_ratings["count"].sum()
    )

    implicit_total = int(
        ratings.loc[rating_values.eq(0), "count"].sum()
    )

    explicit_ratings["percentage"] = (
        explicit_ratings["count"]
        / explicit_total
        * 100
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Explicit rating records",
        f"{explicit_total:,}"
    )

    col2.metric(
        "Implicit feedback records",
        f"{implicit_total:,}"
    )

    fig = px.bar(
        explicit_ratings,
        x="rating",
        y="count",
        text="count",
        hover_data={"percentage": ":.2f"},
        title="Frequency of explicit rating values",
        labels={
            "rating": "Explicit rating",
            "count": "Number of ratings"
        },
        color_discrete_sequence=[PRIMARY]
    )

    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_xaxes(dtick=1)
    fig.update_yaxes(rangemode="tozero")

    show_chart(fig, "eda_explicit_ratings", 420)

    st.caption(
        "Explicit ratings range from 1 to 10. Rating 0 "
        "represents implicit feedback and is excluded from "
        "this chart. Percentages are calculated using only "
        "explicit ratings in the exported source population. "
        "This population is distinct from the final "
        "analytical ISBN catalog."
    )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            books,
            x="mean_rating",
            nbins=25,
            title="Distribution of average book ratings",
            labels={
                "mean_rating": "Mean book rating"
            },
            color_discrete_sequence=[PRIMARY]
        )

        fig.update_yaxes(title="Number of ISBNs")

        show_chart(fig, "eda_mean_rating")

    with right:

        fig = px.box(
            books,
            y="mean_rating",
            points="outliers",
            title="Spread of average book ratings",
            labels={
                "mean_rating": "Mean book rating"
            },
            color_discrete_sequence=[SECONDARY]
        )

        show_chart(fig, "eda_rating_box")

    st.info(
        f"The middle 50% of ISBN-level mean ratings lie "
        f"between {books['mean_rating'].quantile(0.25):.2f} "
        f"and {books['mean_rating'].quantile(0.75):.2f}."
    )

    st.divider()

    # ==================================================
    # RATING ACTIVITY
    # ==================================================

    st.header("Rating activity and variability")

    left, right = st.columns(2)

    with left:

        log_scale = st.checkbox(
            "Use logarithmic rating-count axis",
            value=True,
            key="eda_log_rating_count"
        )

        activity = books[
            books["explicit_rating_count"] > 0
        ]

        fig = px.histogram(
            activity,
            x="explicit_rating_count",
            nbins=35,
            log_x=log_scale,
            title="Rating activity per ISBN",
            labels={
                "explicit_rating_count": "Explicit rating count"
            },
            color_discrete_sequence=[PRIMARY]
        )

        fig.update_yaxes(title="Number of ISBNs")

        show_chart(fig, "eda_rating_activity")

    with right:

        fig = px.histogram(
            books,
            x="rating_std",
            nbins=30,
            title="Variability of reader ratings",
            labels={
                "rating_std": "Rating standard deviation"
            },
            color_discrete_sequence=[SECONDARY]
        )

        fig.update_yaxes(title="Number of ISBNs")

        show_chart(fig, "eda_rating_variability")

    st.caption(
        "Rating count measures observed rating activity. "
        "Rating standard deviation measures disagreement "
        "among readers, rather than predictive uncertainty."
    )

    # ==================================================
    # RELATIONSHIP EXPLORER
    # ==================================================

    st.subheader("Explore rating relationships")

    relationship_options = {
        "Explicit rating count": "explicit_rating_count",
        "Rating standard deviation": "rating_std",
        "Publication year": "year",
        "Description word count":
            "final_description_word_count"
    }

    selected_feature = st.selectbox(
        "Compare mean rating with",
        options=list(relationship_options),
        key="eda_relationship_feature"
    )

    x_column = relationship_options[selected_feature]

    relationship_data = books.dropna(
        subset=[x_column, "mean_rating"]
    ).copy()

    if x_column == "year":

        relationship_data = relationship_data[
            relationship_data["year"] > 0
        ]

    if x_column == "explicit_rating_count":

        relationship_data = relationship_data[
            relationship_data[x_column] > 0
        ]

    if x_column == "final_description_word_count":

        relationship_data = relationship_data[
            relationship_data["description_availability"]
            == "Available"
        ]

    fig = px.scatter(
        relationship_data,
        x=x_column,
        y="mean_rating",
        color="description_availability",
        hover_name="title",
        hover_data=["author", "isbn"],
        log_x=(x_column == "explicit_rating_count"),
        title=f"{selected_feature} vs. mean book rating",
        labels={
            x_column: selected_feature,
            "mean_rating": "Mean book rating",
            "description_availability": "Description"
        },
        color_discrete_map={
            "Available": SECONDARY,
            "Unavailable": ACCENT
        },
        opacity=0.70
    )

    show_chart(fig, "eda_relationship", 480)

    correlation = relationship_data[
        [x_column, "mean_rating"]
    ].corr().iloc[0, 1]

    c1, c2 = st.columns(2)

    c1.metric(
        "Pearson correlation",
        f"{correlation:.3f}"
        if pd.notna(correlation)
        else "Unavailable"
    )

    c2.metric(
        "ISBNs included",
        f"{len(relationship_data):,}"
    )

    st.caption(
        "Correlation is descriptive and does not establish "
        "causation. Pearson correlation is calculated using "
        "the original numerical values, not the log axis."
    )

    st.divider()

    # ==================================================
    # PUBLICATION TRENDS
    # ==================================================

    st.header("Publication trends")

    valid_years = books[
        books["year"].notna()
        & (books["year"] > 0)
    ].copy()

    if not valid_years.empty:

        min_year = int(valid_years["year"].min())
        max_year = int(valid_years["year"].max())

        if min_year < max_year:

            selected_years = st.slider(
                "Publication year range",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year),
                key="eda_year_range"
            )

        else:

            selected_years = (min_year, max_year)

        year_data = valid_years[
            valid_years["year"].between(
                selected_years[0],
                selected_years[1]
            )
        ]

        annual_summary = (
            year_data.groupby("year")
            .agg(
                isbn_count=("isbn", "size"),
                mean_rating=("mean_rating", "mean")
            )
            .reset_index()
            .sort_values("year")
        )

        left, right = st.columns(2)

        with left:

            fig = px.bar(
                annual_summary,
                x="year",
                y="isbn_count",
                title="Catalog ISBNs by publication year",
                labels={
                    "year": "Publication year",
                    "isbn_count": "Number of ISBNs"
                },
                color_discrete_sequence=[PRIMARY]
            )

            show_chart(fig, "eda_publication_count")

        with right:

            fig = px.scatter(
                annual_summary,
                x="year",
                y="mean_rating",
                size="isbn_count",
                hover_data=["isbn_count"],
                title="Average book rating by year",
                labels={
                    "year": "Publication year",
                    "mean_rating": "Mean book rating",
                    "isbn_count": "ISBN count"
                },
                color_discrete_sequence=[SECONDARY]
            )

            show_chart(fig, "eda_publication_rating")

        st.caption(
            "Publication years describe catalog editions. "
            "These counts do not represent historical "
            "publishing-industry output. Bubble size "
            "indicates the number of ISBNs in each year."
        )

    else:

        st.warning("No usable publication years available.")

    st.divider()

    # ==================================================
    # CATALOG COMPOSITION
    # ==================================================

    st.header("Authors and publishers")

    top_n = st.slider(
        "Number of categories to display",
        min_value=5,
        max_value=20,
        value=10,
        step=5,
        key="eda_top_categories"
    )

    left, right = st.columns(2)

    for column, container, color in [
        ("author", left, PRIMARY),
        ("publisher", right, SECONDARY)
    ]:

        category_values = (
            books[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        category_values = category_values[
            category_values != ""
        ]

        counts = (
            category_values.value_counts()
            .head(top_n)
            .rename_axis(column)
            .reset_index(name="isbn_count")
        )

        with container:

            fig = px.bar(
                counts,
                x="isbn_count",
                y=column,
                orientation="h",
                text="isbn_count",
                title=f"Top {top_n} {column}s by ISBN count",
                labels={
                    column: column.title(),
                    "isbn_count": "Number of ISBNs"
                },
                color_discrete_sequence=[color]
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            fig.update_traces(
                textposition="outside",
                cliponaxis=False
            )

            fig.update_xaxes(
                range=[
                    0,
                    max(1, counts["isbn_count"].max() * 1.2)
                ] if not counts.empty else [0, 1]
            )

            show_chart(
                fig,
                f"eda_top_{column}",
                440
            )

    st.caption(
        "These rankings describe representation within "
        "the catalog, not author popularity, book sales "
        "or publisher market share."
    )

    st.divider()

    # ==================================================
    # DESCRIPTION COVERAGE
    # ==================================================

    st.header("Textual metadata and description coverage")

    description_summary = pd.DataFrame({
        "Availability": ["Available", "Unavailable"],
        "ISBNs": [
            description_count,
            total_books - description_count
        ]
    })

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            description_summary,
            names="Availability",
            values="ISBNs",
            hole=0.65,
            title="Validated description availability",
            color="Availability",
            color_discrete_map={
                "Available": SECONDARY,
                "Unavailable": ACCENT
            }
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        fig.add_annotation(
            text=f"<b>{coverage:.1f}%</b>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=25)
        )

        show_chart(fig, "eda_description_coverage")

    with right:

        description_lengths = books[
            has_description
        ].dropna(
            subset=["final_description_word_count"]
        )

        fig = px.histogram(
            description_lengths,
            x="final_description_word_count",
            nbins=35,
            title="Description word count distribution",
            labels={
                "final_description_word_count":
                    "Description word count"
            },
            color_discrete_sequence=[PRIMARY]
        )

        fig.update_yaxes(title="Number of ISBNs")

        show_chart(fig, "eda_description_length")

    st.subheader("Description sources")

    source_counts = (
        books.loc[
            has_description,
            "final_description_source"
        ]
        .fillna("Unspecified")
        .value_counts()
        .rename_axis("Source")
        .reset_index(name="ISBNs")
    )

    fig = px.bar(
        source_counts,
        x="Source",
        y="ISBNs",
        text="ISBNs",
        title="Sources of selected descriptions",
        color="Source",
        color_discrete_sequence=[
            PRIMARY,
            SECONDARY,
            ACCENT
        ]
    )

    fig.update_layout(showlegend=False)

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    show_chart(fig, "eda_description_sources")

    st.subheader("Ratings by description availability")

    fig = px.box(
        books,
        x="description_availability",
        y="mean_rating",
        color="description_availability",
        title="Comparison of average book ratings",
        labels={
            "description_availability":
                "Description availability",
            "mean_rating": "Mean book rating"
        },
        color_discrete_map={
            "Available": SECONDARY,
            "Unavailable": ACCENT
        }
    )

    fig.update_layout(showlegend=False)

    show_chart(fig, "eda_description_rating")

    st.caption(
        "Differences between books with and without "
        "descriptions may reflect catalog composition. "
        "They do not demonstrate that descriptions "
        "cause higher or lower ratings."
    )

    st.divider()

    # ==================================================
    # KEY FINDINGS
    # ==================================================

    st.header("Key findings and interpretation")

    with st.expander(
        "Understanding the analytical population",
        expanded=True
    ):

        st.markdown(
            f"""
            - The final catalog contains **{total_books:,} ISBNs**.
            - **{description_count:,} ISBNs ({coverage:.1f}%)**
              have validated textual descriptions.
            - **{total_books - description_count:,} ISBNs**
              remain in the catalog without validated descriptions.
            - The average ISBN-level mean rating is
              **{books['mean_rating'].mean():.2f}/10**.
            - Rating activity, reader disagreement and
              textual availability are separate analytical
              characteristics.
            """
        )

    with st.expander(
        "Implications for predictive modeling"
    ):

        st.markdown(
            """
            - Missing descriptions motivate the comparison
              of structured and textual feature representations.
            - Rating count and rating standard deviation are
              useful descriptive variables but are excluded
              from the primary rating-prediction features.
            - Descriptive relationships should not be
              interpreted as causal effects.
            - Predictive performance must be assessed using
              the established group-aware evaluation procedure,
              not these full-catalog visualizations.
            """
        )

    st.warning(
        "The analytical catalog is a selected subset of the "
        "original data. Its findings should not automatically "
        "be generalized to all books or readers."
    )

    # ==================================================
    # DATA EXPLORER
    # ==================================================

    st.divider()

    st.header("Explore the analytical dataset")

    with st.expander("View ISBN-level EDA data"):

        st.dataframe(
            books,
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (books).columns},
        )

        st.download_button(
            "Download EDA dataset",
            data=books.to_csv(index=False).encode("utf-8"),
            file_name="bookiq_eda_dataset.csv",
            mime="text/csv",
            key="eda_download"
        )


# Alternative entry-point names for integration
render_eda = render
show_eda = render

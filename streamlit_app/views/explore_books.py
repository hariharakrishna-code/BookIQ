from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@st.cache_data
def load_catalog():

    catalog = pd.read_csv(
        DATA_DIR / "book_catalog.csv",
        dtype={"isbn": str}
    )

    eda = pd.read_csv(
        DATA_DIR / "book_eda.csv",
        dtype={"isbn": str}
    )

    extra_columns = [
        "isbn",
        "explicit_rating_count",
        "rating_std",
        "final_description_word_count",
        "final_description_source"
    ]

    catalog = catalog.merge(
        eda[extra_columns],
        on="isbn",
        how="left",
        validate="one_to_one"
    )

    catalog["year"] = pd.to_numeric(
        catalog["year"],
        errors="coerce"
    )

    catalog["has_description"] = (
        catalog["final_description"]
        .fillna("")
        .str.strip()
        .ne("")
    )

    assert len(catalog) == 1130
    assert catalog["isbn"].is_unique

    return catalog


def render():

    catalog = load_catalog()

    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.markdown("""
    <div class="bookiq-hero">
        <small>BOOKIQ · INTERACTIVE CATALOG</small>
        <h1>Explore Books</h1>
        <p>
            Discover books, investigate rating patterns,
            explore bibliographic information and examine
            individual book profiles.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ========================================================
    # SEARCH AND FILTERS
    # ========================================================

    st.subheader("Discover your next book")

    search = st.text_input(
        "Search the catalog",
        placeholder="Search by title, author, publisher or ISBN..."
    )

    filtered = catalog.copy()

    if search.strip():

        mask = pd.Series(
            False,
            index=filtered.index
        )

        for column in [
            "title",
            "author",
            "publisher",
            "isbn"
        ]:

            mask |= (
                filtered[column]
                .fillna("")
                .astype(str)
                .str.contains(
                    search.strip(),
                    case=False,
                    regex=False
                )
            )

        filtered = filtered.loc[mask]

    with st.expander("Advanced filters", expanded=True):

        c1, c2, c3 = st.columns(3)

        with c1:

            authors = sorted(
                catalog["author"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_authors = st.multiselect(
                "Author",
                authors
            )

        with c2:

            publishers = sorted(
                catalog["publisher"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_publishers = st.multiselect(
                "Publisher",
                publishers
            )

        with c3:

            description_filter = st.selectbox(
                "Description availability",
                [
                    "All books",
                    "With description",
                    "Without description"
                ]
            )

        c4, c5, c6 = st.columns(3)

        with c4:

            valid_years = catalog.loc[
                catalog["year"] > 0,
                "year"
            ]

            year_range = st.slider(
                "Publication year",
                min_value=int(valid_years.min()),
                max_value=int(valid_years.max()),
                value=(
                    int(valid_years.min()),
                    int(valid_years.max())
                )
            )

            include_unknown_year = st.checkbox(
                "Include unknown publication years",
                value=True
            )

        with c5:

            rating_range = st.slider(
                "Observed average rating",
                min_value=0.0,
                max_value=10.0,
                value=(0.0, 10.0),
                step=0.1
            )

        with c6:

            sort_option = st.selectbox(
                "Sort results by",
                [
                    "Highest observed rating",
                    "Highest predicted rating",
                    "Most explicit ratings",
                    "Newest publication",
                    "Title A–Z"
                ]
            )

    # ========================================================
    # APPLY FILTERS
    # ========================================================

    if selected_authors:

        filtered = filtered[
            filtered["author"].isin(selected_authors)
        ]

    if selected_publishers:

        filtered = filtered[
            filtered["publisher"].isin(selected_publishers)
        ]

    if description_filter == "With description":

        filtered = filtered[
            filtered["has_description"]
        ]

    elif description_filter == "Without description":

        filtered = filtered[
            ~filtered["has_description"]
        ]

    year_mask = filtered["year"].between(
        year_range[0],
        year_range[1]
    )

    if include_unknown_year:

        year_mask |= (
            filtered["year"].isna()
            | (filtered["year"] <= 0)
        )

    filtered = filtered[year_mask]

    filtered = filtered[
        filtered["mean_rating"].between(
            rating_range[0],
            rating_range[1]
        )
    ]

    sort_mapping = {
        "Highest observed rating": ("mean_rating", False),
        "Highest predicted rating": ("predicted_rating", False),
        "Most explicit ratings": ("explicit_rating_count", False),
        "Newest publication": ("year", False),
        "Title A–Z": ("title", True)
    }

    sort_column, ascending = sort_mapping[sort_option]

    filtered = filtered.sort_values(
        sort_column,
        ascending=ascending,
        na_position="last"
    ).reset_index(drop=True)

    # ========================================================
    # EMPTY RESULT HANDLING
    # ========================================================

    if filtered.empty:

        st.warning(
            "No books match your current filters. "
            "Try another search or adjust the filters."
        )

        return

    # ========================================================
    # DYNAMIC SUMMARY STATISTICS
    # ========================================================

    st.divider()

    st.subheader("Catalog insights")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Matching books",
        f"{len(filtered):,}",
        help="Number of books matching the current filters."
    )

    c2.metric(
        "Average observed rating",
        f"{filtered['mean_rating'].mean():.2f}"
    )

    c3.metric(
        "Unique authors",
        f"{filtered['author'].nunique():,}"
    )

    c4.metric(
        "Description coverage",
        f"{filtered['has_description'].mean() * 100:.1f}%"
    )

    st.caption(
        f"Showing {len(filtered):,} of "
        f"{len(catalog):,} catalog books."
    )

    # ========================================================
    # INTERACTIVE VISUALIZATIONS
    # ========================================================

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered,
            x="mean_rating",
            nbins=20,
            title="Observed rating distribution",
            labels={
                "mean_rating": "Average observed rating"
            },
            color_discrete_sequence=["#6366F1"]
        )

        fig.update_layout(
            height=350,
            yaxis_title="Number of books",
            bargap=0.08
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        author_counts = (
            filtered["author"]
            .fillna("Unknown")
            .value_counts()
            .head(10)
            .rename_axis("Author")
            .reset_index(name="Books")
            .sort_values("Books")
        )

        fig = px.bar(
            author_counts,
            x="Books",
            y="Author",
            orientation="h",
            title="Most represented authors",
            color_discrete_sequence=["#14B8A6"]
        )

        fig.update_layout(
            height=350,
            yaxis_title=None
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    # ========================================================
    # INTERACTIVE CATALOG TABLE
    # ========================================================

    st.divider()

    st.subheader("Book catalog")

    table_columns = [
        "isbn",
        "title",
        "author",
        "year",
        "publisher",
        "mean_rating",
        "predicted_rating",
        "explicit_rating_count",
        "has_description",
        "prediction_type"
    ]

    st.dataframe(
        filtered[table_columns],
        hide_index=True,
        width="stretch",
        height=450,
        column_config={
            "isbn": "ISBN",
            "title": st.column_config.TextColumn(
                "Book title",
                width="large"
            ),
            "author": "Author",
            "year": st.column_config.NumberColumn(
                "Year",
                format="%d"
            ),
            "publisher": "Publisher",
            "mean_rating": st.column_config.NumberColumn(
                "Observed rating",
                format="%.2f"
            ),
            "predicted_rating": st.column_config.NumberColumn(
                "Predicted rating",
                format="%.2f"
            ),
            "explicit_rating_count": "Explicit ratings",
            "has_description": "Description available",
            "prediction_type": "Prediction type"
        }
    )

    st.download_button(
        "Download filtered catalog",
        data=filtered[table_columns].to_csv(
            index=False
        ).encode("utf-8"),
        file_name="bookiq_filtered_catalog.csv",
        mime="text/csv"
    )

    # ========================================================
    # INDIVIDUAL BOOK PROFILE
    # ========================================================

    st.divider()

    st.subheader("Individual book profile")

    labels = {
        row["isbn"]: (
            f"{row['title']} — {row['author']} "
            f"({row['isbn']})"
        )
        for _, row in filtered.iterrows()
    }

    selected_isbn = st.selectbox(
        "Select a book to explore",
        options=filtered["isbn"].tolist(),
        format_func=lambda isbn: labels[isbn]
    )

    book = filtered.loc[
        filtered["isbn"] == selected_isbn
    ].iloc[0]

    with st.container(border=True):

        left, right = st.columns([3, 2])

        with left:

            st.markdown(f"## {book['title']}")
            st.write(f"**Author:** {book['author']}")
            st.write(f"**Publisher:** {book['publisher']}")

            year = (
                str(int(book["year"]))
                if pd.notna(book["year"])
                and book["year"] > 0
                else "Unknown"
            )

            st.write(f"**Publication year:** {year}")
            st.write(f"**ISBN:** {book['isbn']}")

            if book["has_description"]:

                st.success(
                    "Description available for content-based recommendations."
                )

            else:

                st.warning(
                    "No usable book description is available."
                )

        with right:

            c1, c2 = st.columns(2)

            c1.metric(
                "Observed rating",
                f"{book['mean_rating']:.2f}"
            )

            c2.metric(
                "Predicted rating",
                f"{book['predicted_rating']:.2f}"
            )

            c3, c4 = st.columns(2)

            c3.metric(
                "Explicit ratings",
                f"{int(book['explicit_rating_count']):,}"
            )

            c4.metric(
                "Absolute prediction error",
                f"{abs(book['mean_rating'] - book['predicted_rating']):.2f}"
            )

            st.caption(
                f"Prediction type: {book['prediction_type']}"
            )

    # ========================================================
    # BOOK DESCRIPTION
    # ========================================================

    st.markdown("#### About this book")

    if book["has_description"]:

        st.write(book["final_description"])

        st.caption(
            f"Description source: "
            f"{book['final_description_source']} | "
            f"Words: {int(book['final_description_word_count'])}"
        )

    else:

        st.info(
            "This book remains in the complete catalog "
            "but is not eligible for text-based recommendations."
        )

    # ========================================================
    # RATING COMPARISON
    # ========================================================

    comparison = pd.DataFrame({
        "Rating type": [
            "Observed rating",
            "Predicted rating"
        ],
        "Rating": [
            book["mean_rating"],
            book["predicted_rating"]
        ]
    })

    fig = px.bar(
        comparison,
        x="Rating type",
        y="Rating",
        color="Rating type",
        text="Rating",
        color_discrete_sequence=[
            "#6366F1",
            "#14B8A6"
        ],
        title="Observed versus predicted rating"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    fig.update_layout(
        height=350,
        showlegend=False,
        yaxis=dict(
            range=[
                min(0, comparison["Rating"].min()),
                max(10.5, comparison["Rating"].max() + 0.5)
            ]
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "These are previously generated model predictions. "
        "In-sample predictions are not independent evidence "
        "of predictive generalization. Held-out predictions "
        "are used for the formal model evaluation."
    )

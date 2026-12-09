
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"


@st.cache_data
def load_prediction_data():
    catalog = pd.read_csv(
        DATA_DIR / "book_catalog.csv",
        dtype={"isbn": str}
    )

    diagnostics = pd.read_csv(
        DATA_DIR / "model_diagnostics.csv",
        dtype={"isbn": str}
    )

    models = pd.read_csv(
        DATA_DIR / "final_model_comparison.csv"
    )

    with open(DATA_DIR / "project_summary.json") as f:
        summary = json.load(f)

    return catalog, diagnostics, models, summary


def style_chart(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=25, r=25, t=65, b=35),
        font=dict(color="#E2E8F0"),
        hoverlabel=dict(bgcolor="#1E293B")
    )
    return fig


def render():
    catalog, diagnostics, models, summary = load_prediction_data()

    st.markdown(
        """
        <div style="
            background:linear-gradient(120deg,#1E2855,#4338CA);
            padding:42px;
            border-radius:20px;
            margin-bottom:30px;
            border:1px solid #475569;">
            <p>BOOKIQ · MACHINE LEARNING</p>
            <h1>Rating Prediction</h1>
            <p>Explore machine learning predictions, compare
            observed ratings and investigate model performance
            across the book catalog.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # MODEL OVERVIEW
    # --------------------------------------------------------

    st.subheader("Prediction model overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Catalog predictions", f"{len(catalog):,}")
    c2.metric("Held-out RMSE", f"{summary['test_rmse']:.4f}")
    c3.metric("Held-out MAE", f"{summary['test_mae']:.4f}")
    c4.metric("Held-out R²", f"{summary['test_r2']:.4f}")

    with st.expander("Selected model configuration"):
        st.write("**Model:** Ridge Regression")
        st.write("**Experiment:** E06")
        st.write("**Features:** Structured metadata + TF-IDF/SVD")
        st.write(f"**SVD components:** {summary['svd_components']}")
        st.write(f"**Ridge alpha:** {summary['ridge_alpha']}")
        st.write(f"**Training ISBNs:** {summary['training_books']}")
        st.write(f"**Held-out ISBNs:** {summary['testing_books']}")
        st.write(f"**Cross-validation RMSE:** {summary['cv_rmse']:.4f}")

    st.divider()

    # --------------------------------------------------------
    # INTERACTIVE BOOK SELECTION
    # --------------------------------------------------------

    st.subheader("Explore a rating prediction")

    held_out_isbns = set(diagnostics["isbn"])

    population = st.radio(
        "Prediction population",
        [
            "All catalog books",
            "Held-out test books",
            "Training books"
        ],
        horizontal=True,
        key="prediction_population"
    )

    filtered = catalog.copy()

    if population == "Held-out test books":
        filtered = filtered[
            filtered["isbn"].isin(held_out_isbns)
        ]

    elif population == "Training books":
        filtered = filtered[
            ~filtered["isbn"].isin(held_out_isbns)
        ]

    query = st.text_input(
        "Search for a book",
        placeholder="Enter a title, author or ISBN...",
        key="prediction_search"
    ).strip()

    if query:
        mask = pd.Series(False, index=filtered.index)

        for column in ["title", "author", "isbn"]:
            mask |= filtered[column].fillna("").astype(str).str.contains(
                query, case=False, regex=False
            )

        filtered = filtered[mask]

    st.caption(f"{len(filtered):,} matching books")

    if filtered.empty:
        st.warning("No matching books. Try another search.")
    else:
        filtered = filtered.sort_values("title")
        lookup = filtered.set_index("isbn")

        selected_isbn = st.selectbox(
            "Select a book",
            filtered["isbn"].tolist(),
            format_func=lambda isbn: (
                f"{lookup.loc[isbn, 'title']} — "
                f"{lookup.loc[isbn, 'author']} ({isbn})"
            ),
            key="prediction_selected_book"
        )

        book = lookup.loc[selected_isbn]

        actual = float(book["mean_rating"])
        predicted = float(book["predicted_rating"])
        error = abs(actual - predicted)

        st.subheader(str(book["title"]))
        st.caption(f"{book['author']} · ISBN: {selected_isbn}")

        a, b, c = st.columns(3)

        a.metric("Predicted rating", f"{predicted:.2f}/10")
        b.metric("Observed rating", f"{actual:.2f}/10")
        c.metric("Absolute error", f"{error:.3f}")

        if selected_isbn in held_out_isbns:
            st.success(
                "Held-out prediction: this ISBN belongs to "
                "the independent test population."
            )
        else:
            st.info(
                "Training prediction: this is an in-sample "
                "estimate, not independent evidence of generalization."
            )

        fig = go.Figure(go.Bar(
            x=["Observed rating", "Predicted rating"],
            y=[actual, predicted],
            marker_color=[PRIMARY, SECONDARY],
            text=[f"{actual:.2f}", f"{predicted:.2f}"],
            textposition="outside",
            hovertemplate="%{x}: %{y:.3f}<extra></extra>"
        ))

        fig.update_layout(
            title="Observed versus predicted rating",
            yaxis_title="Rating",
            yaxis_range=[
                min(0, actual, predicted),
                max(10.5, actual + 0.5, predicted + 0.5)
            ]
        )

        st.plotly_chart(
            style_chart(fig, 350),
            width="stretch"
        )

        # ----------------------------------------------------
        # INDIVIDUAL MODEL COMPARISON
        # ----------------------------------------------------

        if selected_isbn in held_out_isbns:

            st.subheader("Prediction across model experiments")

            row = diagnostics.loc[
                diagnostics["isbn"] == selected_isbn
            ].iloc[0]

            records = []

            for _, model in models.iterrows():
                experiment = str(model["Experiment"])
                column = f"prediction_{experiment}"

                if column in diagnostics.columns:
                    value = float(row[column])

                    records.append({
                        "Experiment": experiment,
                        "Model": model["Model"],
                        "Representation": model["Representation"],
                        "Predicted rating": value,
                        "Absolute error": abs(actual - value)
                    })

            comparison = pd.DataFrame(records)

            if not comparison.empty:
                fig = px.bar(
                    comparison,
                    x="Experiment",
                    y="Predicted rating",
                    hover_data=[
                        "Model",
                        "Representation",
                        "Absolute error"
                    ],
                    color_discrete_sequence=[PRIMARY],
                    title="Predictions from evaluated experiments"
                )

                fig.add_hline(
                    y=actual,
                    line_dash="dash",
                    line_color=SECONDARY,
                    annotation_text="Observed rating"
                )

                st.plotly_chart(
                    style_chart(fig),
                    width="stretch"
                )

                st.dataframe(
                    comparison.round(4),
                    hide_index=True,
                    width="stretch",
                    column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (comparison.round(4)).columns},
                )

        else:
            st.caption(
                "Individual cross-model comparisons are available "
                "for held-out test ISBNs."
            )

        with st.expander("Book description"):
            description = book["final_description"]

            if pd.isna(description) or not str(description).strip():
                st.info("No validated description is available.")
            else:
                st.write(str(description))

    st.divider()

    # --------------------------------------------------------
    # HELD-OUT PREDICTION DIAGNOSTICS
    # --------------------------------------------------------

    st.subheader("Held-out prediction diagnostics")

    st.caption(
        "The following charts use only the 236 held-out ISBNs, "
        "regardless of the book selection above."
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            diagnostics,
            x="actual_rating",
            y="predicted_rating",
            hover_name="title",
            hover_data=["isbn", "absolute_error"],
            color_discrete_sequence=[PRIMARY],
            title="Actual versus predicted ratings",
            labels={
                "actual_rating": "Observed rating",
                "predicted_rating": "Predicted rating"
            },
            opacity=0.75
        )

        low = min(
            diagnostics["actual_rating"].min(),
            diagnostics["predicted_rating"].min()
        )

        high = max(
            diagnostics["actual_rating"].max(),
            diagnostics["predicted_rating"].max()
        )

        fig.add_trace(go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Perfect prediction",
            line=dict(color=SECONDARY, dash="dash")
        ))

        fig.update_yaxes(scaleanchor="x", scaleratio=1)

        st.plotly_chart(
            style_chart(fig, 430),
            width="stretch"
        )

    with col2:
        fig = px.histogram(
            diagnostics,
            x="residual",
            nbins=25,
            color_discrete_sequence=[SECONDARY],
            title="Residual distribution",
            labels={"residual": "Residual"}
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color=ACCENT
        )

        st.plotly_chart(
            style_chart(fig, 430),
            width="stretch"
        )

    fig = px.histogram(
        diagnostics,
        x="absolute_error",
        nbins=25,
        color_discrete_sequence=[PRIMARY],
        title="Distribution of absolute prediction errors",
        labels={"absolute_error": "Absolute error"}
    )

    st.plotly_chart(
        style_chart(fig, 350),
        width="stretch"
    )

    st.subheader("Prediction error summary")

    errors = diagnostics["absolute_error"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Median error", f"{errors.median():.3f}")
    c2.metric("Maximum error", f"{errors.max():.3f}")
    c3.metric(
        "Within 0.5 rating points",
        f"{(errors <= 0.5).mean() * 100:.1f}%"
    )
    c4.metric(
        "Within 1 rating point",
        f"{(errors <= 1).mean() * 100:.1f}%"
    )

    with st.expander("Largest prediction errors"):
        largest = diagnostics.nlargest(10, "absolute_error")

        st.dataframe(
            largest[[
                "isbn",
                "title",
                "actual_rating",
                "predicted_rating",
                "absolute_error"
            ]].round(4),
            hide_index=True,
            width="stretch",
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (largest[[
                "isbn",
                "title",
                "actual_rating",
                "predicted_rating",
                "absolute_error"
            ]].round(4)).columns},
        )

    st.download_button(
        "Download held-out predictions",
        data=diagnostics.to_csv(index=False).encode("utf-8"),
        file_name="bookiq_held_out_predictions.csv",
        mime="text/csv"
    )

    st.divider()

    # --------------------------------------------------------
    # INTERPRETATION AND LIMITATIONS
    # --------------------------------------------------------

    st.subheader("Understanding the predictions")

    st.write(
        "BookIQ estimates the average explicit rating of a book, "
        "rather than predicting an individual reader's preference."
    )

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "RMSE reduction versus naive baseline",
            f"{summary['baseline_improvement_pct']:.2f}%"
        )

    with c2:
        st.metric(
            "Incremental NLP improvement",
            f"{summary['incremental_nlp_improvement_pct']:.2f}%"
        )

    lower, upper = summary["nlp_bootstrap_ci"]

    st.warning(
        f"The 95% bootstrap confidence interval for the "
        f"incremental RMSE reduction is ({lower:.4f}, "
        f"{upper:.4f}). Because it includes zero, the "
        "additional predictive benefit of textual features "
        "remains inconclusive."
    )

    st.caption(
        "This page retrieves previously computed model predictions. "
        "Live inference for entirely new books is not yet enabled. "
        "Predictions are estimates, not guaranteed future ratings."
    )


# Compatible page entry points
show = render
main = render
render_page = render
render_rating_prediction = render
show_rating_prediction = render

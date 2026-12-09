
from pathlib import Path
import json
import ast

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"

PRIMARY = "#6366F1"
SECONDARY = "#14B8A6"
ACCENT = "#F59E0B"
RED = "#F87171"
MUTED = "#94A3B8"

EXPERIMENT_NAMES = {
    "E01": "Training mean",
    "E02": "Metadata only",
    "E03": "Extended metadata",
    "E04": "Metadata + Bag-of-Words",
    "E05": "Metadata + TF-IDF",
    "E06": "Metadata + SVD",
    "E07": "TF-IDF only",
    "E08": "Random Forest"
}


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_model_data():

    with open(
        DATA_DIR / "project_summary.json",
        encoding="utf-8"
    ) as f:
        summary = json.load(f)

    results = pd.read_csv(
        DATA_DIR / "model_results.csv"
    )

    comparison = pd.read_csv(
        DATA_DIR / "final_model_comparison.csv"
    )

    diagnostics = pd.read_csv(
        DATA_DIR / "model_diagnostics.csv",
        dtype={
            "isbn": str,
            "split_group": str
        }
    )

    thresholds = pd.read_csv(
        DATA_DIR / "prediction_thresholds.csv"
    )

    description = pd.read_csv(
        DATA_DIR / "description_performance.csv"
    )

    splits = pd.read_csv(
        DATA_DIR / "split_summary.csv"
    )

    return (
        summary,
        results,
        comparison,
        diagnostics,
        thresholds,
        description,
        splits
    )


# ============================================================
# SHARED VISUALIZATION HELPERS
# ============================================================

def show_chart(fig, key, height=420):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#E5E7EB",
            size=13
        ),
        height=height,
        margin=dict(l=25, r=30, t=65, b=35),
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


def experiment_color(experiment, selected):

    if experiment == selected:
        return SECONDARY

    if experiment == "E01":
        return ACCENT

    return PRIMARY


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    residuals = actual - predicted

    mae = np.mean(np.abs(residuals))
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    r2 = (
        1 - np.sum(residuals ** 2) / denominator
        if denominator > 0
        else np.nan
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# MAIN PAGE
# ============================================================

def render():

    (
        summary,
        results,
        comparison,
        diagnostics,
        thresholds,
        description,
        splits
    ) = load_model_data()

    selected = summary["selected_experiment"]

    comparison = comparison.sort_values(
        "Rank"
    ).reset_index(drop=True)

    selected_row = comparison.loc[
        comparison["Experiment"] == selected
    ].iloc[0]

    # --------------------------------------------------------
    # HERO
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="bookiq-hero">
            <p>BOOKIQ · MODEL PERFORMANCE</p>
            <h1>Measuring what our models actually learn.</h1>
            <p>
                Explore predictive accuracy, experimental comparisons,
                held-out diagnostics and the contribution of natural
                language descriptions to book rating prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        f'Selected experiment: {selected} · '
        f'{summary["selected_model"]} · '
        f'{summary["text_representation"]}'
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test RMSE",
        f'{summary["test_rmse"]:.4f}'
    )

    c2.metric(
        "Test MAE",
        f'{summary["test_mae"]:.4f}'
    )

    c3.metric(
        "Test R²",
        f'{summary["test_r2"]:.4f}'
    )

    c4.metric(
        "Baseline improvement",
        f'{summary["baseline_improvement_pct"]:.2f}%'
    )

    st.caption(
        "RMSE and MAE are expressed in rating points. "
        "Lower errors and higher R² values are preferred."
    )

    st.divider()

    # --------------------------------------------------------
    # 1. EXPERIMENTAL DESIGN
    # --------------------------------------------------------

    st.header("01 · Experimental design")

    st.markdown(
        """
        The predictive task estimates the mean explicit rating of an
        ISBN using book metadata and available textual descriptions.

        Eight experiments compare a naive baseline, structured
        metadata, lexical representations, dimensionality reduction
        and an alternative nonlinear model.
        """
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Eligible ISBNs",
        f'{summary["total_books"]:,}'
    )

    c2.metric(
        "Training ISBNs",
        f'{summary["training_books"]:,}'
    )

    c3.metric(
        "Held-out ISBNs",
        f'{summary["testing_books"]:,}'
    )

    c4.metric(
        "Model experiments",
        len(results)
    )

    left, right = st.columns(2)

    with left:

        split_plot = splits.loc[
            splits["dataset"].isin(["Training", "Testing"])
        ]

        fig = px.pie(
            split_plot,
            names="dataset",
            values="isbn_count",
            hole=0.65,
            title="Group-aware data partition",
            color="dataset",
            color_discrete_map={
                "Training": PRIMARY,
                "Testing": SECONDARY
            }
        )

        fig.update_traces(
            textinfo="label+percent",
            textposition="inside"
        )

        show_chart(fig, "mp_split", 340)

    with right:

        st.subheader("Validation protocol")

        st.markdown(
            """
            - Group-aware training and testing partition.
            - Five-fold group-aware cross-validation.
            - Training-only learned feature transformations.
            - Model selection based on cross-validation RMSE.
            - Common held-out test population across experiments.
            - Rating-derived predictors excluded.
            """
        )

    with st.expander("Population eligibility and rating threshold"):

        fig = px.line(
            thresholds,
            x="minimum_explicit_ratings",
            y="eligible_isbns",
            markers=True,
            log_y=True,
            title="Catalog size across eligibility thresholds",
            labels={
                "minimum_explicit_ratings":
                    "Minimum explicit ratings",
                "eligible_isbns":
                    "Eligible ISBNs (log scale)"
            }
        )

        fig.update_traces(
            line_color=PRIMARY,
            marker_size=9
        )

        fig.add_vline(
            x=30,
            line_dash="dash",
            line_color=SECONDARY
        )

        show_chart(fig, "mp_thresholds", 350)

        st.caption(
            "The modeling population contains ISBNs with at least "
            "30 explicit ratings. This threshold is intended to reduce "
            "rating-mean instability, but limits generalization "
            "to less frequently rated books."
        )

        st.dataframe(
            thresholds,
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (thresholds).columns},
        )

    st.divider()

    # --------------------------------------------------------
    # 2. MODEL COMPARISON
    # --------------------------------------------------------

    st.header("02 · Experimental model comparison")

    metric_options = {
        "Cross-validation RMSE": "CV_RMSE",
        "Cross-validation MAE": "CV_MAE",
        "Cross-validation R²": "CV_R2",
        "Test RMSE": "Test_RMSE",
        "Test MAE": "Test_MAE",
        "Test R²": "Test_R2"
    }

    metric_label = st.selectbox(
        "Choose evaluation metric",
        list(metric_options.keys()),
        key="mp_comparison_metric"
    )

    metric = metric_options[metric_label]
    higher_is_better = metric.endswith("R2")

    plot_df = comparison.sort_values(
        metric,
        ascending=higher_is_better
    ).copy()

    plot_df["Label"] = (
        plot_df["Experiment"]
        + " · "
        + plot_df["Representation"]
        + " ("
        + plot_df["Model"]
        + ")"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=plot_df[metric],
            y=plot_df["Label"],
            orientation="h",
            marker_color=[
                experiment_color(exp, selected)
                for exp in plot_df["Experiment"]
            ],
            text=plot_df[metric].map(
                lambda value: f"{value:.4f}"
            ),
            textposition=(
                "inside" if metric == "CV_RMSE" else "outside"
            ),
            insidetextanchor="middle",
            textfont=dict(size=12),
            cliponaxis=False,
            error_x=(
                dict(
                    type="data",
                    array=plot_df["CV_RMSE_STD"],
                    visible=True
                )
                if metric == "CV_RMSE"
                else None
            ),
            hovertemplate=(
                "%{y}<br>Value: %{x:.5f}<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=metric_label,
        xaxis_title=metric_label,
        yaxis_title=""
    )

    fig.update_yaxes(automargin=True)
    fig.update_xaxes(automargin=True)

    show_chart(fig, "mp_model_comparison", 550)

    st.caption(
        "Teal = selected model · Purple = alternative experiments · "
        "Orange = naive baseline. CV RMSE error bars represent "
        "standard deviation across validation folds."
    )

    st.info(
        "E06 remains the selected model because it achieved the "
        "lowest cross-validation RMSE. E05 has a slightly lower "
        "held-out test RMSE, but the test set is not used to "
        "reselect the model."
    )

    display_columns = [
        "Rank",
        "Experiment",
        "Model",
        "Representation",
        "CV_RMSE",
        "CV_RMSE_STD",
        "Test_RMSE",
        "Test_MAE",
        "Test_R2",
        "Selected_Model"
    ]

    st.dataframe(
        comparison[display_columns].round(4),
        width="stretch",
        hide_index=True,
        column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (comparison[display_columns].round(4)).columns},
    )

    with st.expander("Complete experimental results"):

        st.dataframe(
            comparison.round(5),
            width="stretch",
            hide_index=True,
            column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (comparison.round(5)).columns},
        )

        st.download_button(
            "Download experimental results",
            data=comparison.to_csv(index=False),
            file_name="bookiq_model_comparison.csv",
            mime="text/csv",
            key="mp_download_results"
        )

    st.divider()

    # --------------------------------------------------------
    # 3. CROSS-VALIDATION VS TEST PERFORMANCE
    # --------------------------------------------------------

    st.header("03 · Generalization performance")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=comparison["Experiment"],
            y=comparison["CV_RMSE"],
            name="Cross-validation RMSE",
            marker_color=PRIMARY,
            error_y=dict(
                type="data",
                array=comparison["CV_RMSE_STD"]
            )
        )
    )

    fig.add_trace(
        go.Bar(
            x=comparison["Experiment"],
            y=comparison["Test_RMSE"],
            name="Held-out test RMSE",
            marker_color=SECONDARY
        )
    )

    fig.update_layout(
        title="Validation and held-out prediction error",
        barmode="group",
        xaxis_title="Experiment",
        yaxis_title="RMSE"
    )

    show_chart(fig, "mp_generalization")

    left, right = st.columns(2)

    with left:

        st.metric(
            "Selected model CV RMSE",
            f'{selected_row["CV_RMSE"]:.4f}'
        )

        st.metric(
            "CV fold standard deviation",
            f'{selected_row["CV_RMSE_STD"]:.4f}'
        )

    with right:

        st.metric(
            "Selected model test RMSE",
            f'{selected_row["Test_RMSE"]:.4f}'
        )

        st.metric(
            "Test − CV RMSE",
            f'{selected_row["RMSE_Generalization_Gap"]:+.4f}'
        )

    st.caption(
        "A negative generalization gap means the observed test "
        "RMSE is lower than the mean validation RMSE. This does "
        "not independently establish the absence of overfitting."
    )

    st.divider()

    # --------------------------------------------------------
    # 4. SELECTED MODEL CONFIGURATION
    # --------------------------------------------------------

    st.header("04 · Selected model configuration")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Experiment",
        selected
    )

    c2.metric(
        "Algorithm",
        "Ridge"
    )

    c3.metric(
        "Regularization alpha",
        summary["ridge_alpha"]
    )

    c4.metric(
        "SVD components",
        summary["svd_components"]
    )

    st.markdown(
        """
        The selected model combines structured book metadata
        with a reduced-dimensional TF-IDF representation.

        Ridge regression applies L2 regularization to limit
        coefficient magnitude and improve stability when
        predictors are numerous or correlated.
        """
    )

    st.latex(
        r"\hat{\beta}=\arg\min_{\beta}"
        r"\left[\sum_{i=1}^{n}(y_i-\hat{y}_i)^2"
        r"+\alpha\|\beta\|_2^2\right]"
    )

    with st.expander("Selected hyperparameters and fitting time"):

        raw_parameters = selected_row["Best_Parameters"]

        if pd.notna(raw_parameters):

            try:
                st.json(
                    ast.literal_eval(str(raw_parameters))
                )

            except (ValueError, SyntaxError):
                st.code(str(raw_parameters))

        st.metric(
            "Recorded training time",
            f'{selected_row["Training_Time_Seconds"]:.2f} seconds'
        )

        st.caption(
            "Recorded fitting time is specific to the original "
            "experimental environment."
        )

    st.divider()

    # --------------------------------------------------------
    # 5. INTERACTIVE PREDICTION DIAGNOSTICS
    # --------------------------------------------------------

    st.header("05 · Actual versus predicted ratings")

    left, right = st.columns(2)

    experiments = comparison["Experiment"].tolist()

    with left:

        diagnostic_exp = st.selectbox(
            "Diagnostic experiment",
            experiments,
            index=experiments.index(selected),
            format_func=lambda exp: (
                f"{exp} · {EXPERIMENT_NAMES.get(exp, exp)}"
            ),
            key="mp_diagnostic_experiment"
        )

    with right:

        availability = st.selectbox(
            "Description availability",
            [
                "All test books",
                "With description",
                "Without description"
            ],
            key="mp_diagnostic_availability"
        )

    diagnostic_df = diagnostics.copy()

    if availability != "All test books":

        diagnostic_df = diagnostic_df.loc[
            diagnostic_df["description_availability"]
            == availability
        ].copy()

    diagnostic_df["Prediction"] = diagnostic_df[
        f"prediction_{diagnostic_exp}"
    ]

    diagnostic_df["Residual"] = (
        diagnostic_df["actual_rating"]
        - diagnostic_df["Prediction"]
    )

    diagnostic_df["Absolute error"] = (
        diagnostic_df["Residual"].abs()
    )

    metrics = calculate_metrics(
        diagnostic_df["actual_rating"],
        diagnostic_df["Prediction"]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test ISBNs", len(diagnostic_df))
    c2.metric("MAE", f'{metrics["MAE"]:.4f}')
    c3.metric("RMSE", f'{metrics["RMSE"]:.4f}')
    c4.metric("R²", f'{metrics["R2"]:.4f}')

    axis_min = min(
        diagnostic_df["actual_rating"].min(),
        diagnostic_df["Prediction"].min()
    ) - 0.15

    axis_max = max(
        diagnostic_df["actual_rating"].max(),
        diagnostic_df["Prediction"].max()
    ) + 0.15

    fig = px.scatter(
        diagnostic_df,
        x="actual_rating",
        y="Prediction",
        color="description_availability",
        hover_name="title",
        hover_data=[
            "isbn",
            "author",
            "Absolute error"
        ],
        color_discrete_map={
            "With description": PRIMARY,
            "Without description": ACCENT
        },
        title=f"Actual versus predicted ratings · {diagnostic_exp}",
        labels={
            "actual_rating": "Actual mean rating",
            "Prediction": "Predicted mean rating",
            "description_availability":
                "Description availability"
        }
    )

    fig.update_traces(
        marker=dict(
            size=8,
            opacity=0.75
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[axis_min, axis_max],
            y=[axis_min, axis_max],
            mode="lines",
            name="Perfect prediction",
            line=dict(
                color=MUTED,
                dash="dash"
            )
        )
    )

    fig.update_xaxes(
        range=[axis_min, axis_max]
    )

    fig.update_yaxes(
        range=[axis_min, axis_max],
        scaleanchor="x",
        scaleratio=1
    )

    show_chart(fig, "mp_actual_predicted", 530)

    st.caption(
        "Points above the diagonal indicate overprediction; "
        "points below it indicate underprediction. Each point "
        "represents one held-out ISBN."
    )

    st.divider()

    # --------------------------------------------------------
    # 6. RESIDUAL AND ERROR ANALYSIS
    # --------------------------------------------------------

    st.header("06 · Residual and error analysis")

    st.caption(
        f"Diagnostics follow the selected experiment "
        f"({diagnostic_exp}) and description filter "
        f"({availability})."
    )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            diagnostic_df,
            x="Residual",
            nbins=25,
            title="Residual distribution",
            color_discrete_sequence=[PRIMARY]
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color=ACCENT
        )

        fig.update_layout(
            xaxis_title="Actual − predicted rating",
            yaxis_title="ISBN count"
        )

        show_chart(fig, "mp_residual_hist")

    with right:

        fig = px.scatter(
            diagnostic_df,
            x="Prediction",
            y="Residual",
            hover_name="title",
            title="Residuals versus fitted ratings",
            color_discrete_sequence=[SECONDARY]
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color=ACCENT
        )

        fig.update_traces(
            marker=dict(
                size=7,
                opacity=0.7
            )
        )

        show_chart(fig, "mp_residual_scatter")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean residual",
        f'{diagnostic_df["Residual"].mean():+.4f}'
    )

    c2.metric(
        "Median absolute error",
        f'{diagnostic_df["Absolute error"].median():.4f}'
    )

    c3.metric(
        "Within 0.5 rating points",
        f'{100 * diagnostic_df["Absolute error"].le(0.5).mean():.1f}%'
    )

    c4.metric(
        "Within 1 rating point",
        f'{100 * diagnostic_df["Absolute error"].le(1.0).mean():.1f}%'
    )

    fig = px.histogram(
        diagnostic_df,
        x="Absolute error",
        nbins=25,
        title="Distribution of absolute prediction errors",
        color_discrete_sequence=[SECONDARY]
    )

    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color=ACCENT
    )

    fig.add_vline(
        x=1.0,
        line_dash="dash",
        line_color=RED
    )

    show_chart(fig, "mp_absolute_errors", 360)

    st.subheader("Explore individual prediction errors")

    error_order = st.radio(
        "Display books by",
        ["Largest errors", "Smallest errors"],
        horizontal=True,
        key="mp_error_order"
    )

    display_count = st.slider(
        "Number of books",
        min_value=5,
        max_value=25,
        value=10,
        step=5,
        key="mp_error_count"
    )

    error_table = diagnostic_df.sort_values(
        "Absolute error",
        ascending=(error_order == "Smallest errors")
    ).head(display_count)

    error_columns = [
        "isbn",
        "title",
        "author",
        "actual_rating",
        "Prediction",
        "Residual",
        "Absolute error",
        "description_availability"
    ]

    st.dataframe(
        error_table[error_columns].round(4),
        width="stretch",
        hide_index=True,
        column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (error_table[error_columns].round(4)).columns},
    )

    st.download_button(
        "Download filtered prediction diagnostics",
        data=diagnostic_df[error_columns].to_csv(
            index=False
        ),
        file_name=f"bookiq_{diagnostic_exp}_diagnostics.csv",
        mime="text/csv",
        key="mp_download_diagnostics"
    )

    st.caption(
        "Positive residuals indicate underprediction. Negative "
        "residuals indicate overprediction. These diagnostics "
        "are descriptive and are not used for additional model tuning."
    )

    st.divider()

    # --------------------------------------------------------
    # 7. NLP CONTRIBUTION
    # --------------------------------------------------------

    st.header("07 · Does NLP improve prediction?")

    st.markdown(
        """
        The central research question is whether natural language
        descriptions provide additional predictive information
        beyond structured metadata.
        """
    )

    contribution = pd.DataFrame({
        "Experiment": ["E01", "E03", selected],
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
        contribution,
        x="Representation",
        y="Test RMSE",
        color="Representation",
        color_discrete_map={
            "Training mean": ACCENT,
            "Extended metadata": PRIMARY,
            "Metadata + NLP": SECONDARY
        },
        text="Test RMSE",
        title="Incremental contribution of textual features"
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

    show_chart(fig, "mp_nlp_contribution")

    baseline = summary["baseline_test_rmse"]
    extended = summary["extended_metadata_test_rmse"]
    final = summary["test_rmse"]

    improvement = extended - final

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Improvement over naive baseline",
        f'{summary["baseline_improvement_pct"]:.2f}%'
    )

    c2.metric(
        "Incremental NLP improvement",
        f'{summary["incremental_nlp_improvement_pct"]:.2f}%'
    )

    c3.metric(
        "Absolute NLP RMSE reduction",
        f"{improvement:.5f}"
    )

    st.subheader("Uncertainty in the NLP contribution")

    ci_low, ci_high = summary["nlp_bootstrap_ci"]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[improvement],
            y=["NLP improvement"],
            mode="markers",
            marker=dict(
                size=14,
                color=SECONDARY
            ),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[ci_high - improvement],
                arrayminus=[improvement - ci_low],
                color=PRIMARY,
                thickness=3,
                width=12
            ),
            name="Observed improvement"
        )
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=ACCENT
    )

    fig.update_layout(
        title="Bootstrap interval for incremental RMSE improvement",
        xaxis_title="RMSE(E03) − RMSE(E06)",
        showlegend=False
    )

    show_chart(fig, "mp_bootstrap_interval", 260)

    st.caption(
        f"Bootstrap interval: [{ci_low:.5f}, {ci_high:.5f}]. "
        "Positive values favor the NLP-enhanced model."
    )

    if ci_low <= 0 <= ci_high:

        st.warning(
            "The interval includes zero. Although the selected "
            "NLP-enhanced model has lower observed RMSE than "
            "extended metadata, the evidence is insufficient "
            "to establish a reliable incremental improvement."
        )

    st.subheader("Performance by description availability")

    subgroup_metric = st.selectbox(
        "Subgroup evaluation metric",
        ["RMSE", "MAE", "R2"],
        key="mp_subgroup_metric"
    )

    fig = px.bar(
        description,
        x="Description availability",
        y=subgroup_metric,
        color="Experiment",
        barmode="group",
        color_discrete_map={
            "E01": ACCENT,
            "E03": PRIMARY,
            "E06": SECONDARY
        },
        text=subgroup_metric,
        hover_data=["ISBNs"],
        title="Prediction performance across description groups"
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title=subgroup_metric
    )

    show_chart(fig, "mp_description_performance")

    st.dataframe(
        description.round(4),
        width="stretch",
        hide_index=True,
        column_config={column: label for column, label in {'isbn': 'ISBN', 'title': 'Book title', 'author': 'Author', 'publisher': 'Publisher', 'year': 'Publication year', 'dataset': 'Dataset', 'isbn_count': 'ISBNs', 'unique_groups': 'Unique groups', 'with_description': 'With description', 'without_description': 'Without description', 'population_percentage': 'Population (%)', 'description_coverage_percentage': 'Description coverage (%)', 'description_source': 'Description source', 'percentage': 'Percentage (%)', 'column': 'Column', 'dtype': 'Data type', 'missing_count': 'Missing values', 'blank_count': 'Blank values', 'missing_or_blank_pct': 'Missing or blank (%)', 'unique_nonmissing_values': 'Unique nonmissing values', 'eligibility': 'Feature eligibility', 'mean_rating': 'Observed rating', 'explicit_rating_count': 'Explicit ratings', 'rating_std': 'Rating standard deviation', 'final_description_word_count': 'Description word count', 'split_group': 'Connected group', 'feature_id': 'Feature ID', 'representation': 'Representation', 'category': 'Category', 'structured_features': 'Structured features', 'textual_features': 'Textual features', 'total_features': 'Total features', 'training_shape': 'Training shape', 'testing_shape': 'Testing shape', 'matrix_type': 'Matrix type', 'training_sparsity_percentage': 'Training sparsity (%)', 'training_memory_MB': 'Training memory (MiB)', 'term': 'Term', 'total_frequency': 'Total frequency', 'document_frequency': 'Document frequency', 'idf': 'Inverse document frequency', 'total_tfidf_weight': 'Total TF-IDF weight', 'mean_tfidf_weight': 'Mean TF-IDF weight', 'components': 'SVD components', 'exploratory_variance_percentage': 'Exploratory variance (%)', 'independently_fitted_variance_percentage': 'Explained variance (%)', 'feature_reduction_percentage': 'Feature reduction (%)', 'fit_seconds': 'Fit time (seconds)', 'CV_MAE': 'CV MAE', 'CV_MSE': 'CV MSE', 'CV_RMSE': 'CV RMSE', 'CV_RMSE_STD': 'CV RMSE fold SD', 'CV_R2': 'CV R²', 'Test_MAE': 'Test MAE', 'Test_MSE': 'Test MSE', 'Test_RMSE': 'Test RMSE', 'Test_R2': 'Test R²', 'R2': 'R²', 'Best_Parameters': 'Best parameters', 'Training_Time_Seconds': 'Training time (seconds)', 'RMSE_Improvement_Pct': 'CV RMSE improvement (%)', 'Test_RMSE_Improvement_Pct': 'Test RMSE improvement (%)', 'RMSE_Generalization_Gap': 'RMSE generalization gap', 'Selected_Model': 'Selected model', 'actual_rating': 'Observed rating', 'predicted_rating': 'Predicted rating', 'absolute_error': 'Absolute error', 'residual': 'Residual', 'description_availability': 'Description availability', 'description_missing': 'Description missing', 'minimum_explicit_ratings': 'Minimum explicit ratings', 'eligible_isbns': 'Eligible ISBNs', 'total_explicit_ratings': 'Total explicit ratings', 'catalog_percentage': 'Catalog coverage (%)', 'query_isbn': 'Query ISBN', 'query_title': 'Query title', 'recommendations_returned': 'Recommendations returned', 'top_1_similarity': 'Top-one similarity', 'mean_top_5_similarity': 'Mean top-five similarity', 'lowest_returned_similarity': 'Lowest returned similarity'}.items() if column in (description.round(4)).columns},
    )

    st.markdown(
        """
        The NLP-enhanced model improves observed RMSE over extended
        metadata for books with descriptions, but performs worse
        for books without descriptions.

        The missing-description subgroup contains only 29 test ISBNs,
        so its results should be interpreted cautiously.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # 8. RESEARCH CONCLUSIONS
    # --------------------------------------------------------

    st.header("08 · Research conclusions and limitations")

    left, right = st.columns(2)

    with left:

        st.subheader("Key findings")

        st.markdown(
            f"""
            - {selected} achieved the lowest cross-validation RMSE.
            - The selected model reduced held-out RMSE by
              **{summary["baseline_improvement_pct"]:.2f}%**
              relative to the training-mean baseline.
            - Textual features provided a small observed improvement
              over extended metadata.
            - The model achieved a held-out R² of
              **{summary["test_r2"]:.4f}**.
            - Observed predictive performance differs between
              description-availability subgroups.
            """
        )

    with right:

        st.subheader("Methodological limitations")

        st.markdown(
            """
            - The model explains only a modest proportion of
              held-out rating variation.
            - The bootstrap interval includes zero.
            - The sample favors frequently rated books.
            - Missing descriptions provide no lexical information.
            - Book ratings are subjective and influenced by
              factors not represented in the available features.
            - Grouping reduces but cannot eliminate all possible
              semantic overlap.
            - No external dataset validation is presented.
            """
        )

    st.subheader("Overall research interpretation")

    st.markdown(
        """
        Structured metadata provides useful predictive information
        relative to the naive baseline. Adding textual descriptions
        produces a small observed improvement in the selected model,
        but the available uncertainty analysis does not establish
        that this improvement is reliable.

        The results support a cautious interpretation of NLP as a
        potentially useful complementary feature source rather than
        a guaranteed improvement in book rating prediction.
        """
    )

    st.caption(
        "All performance results are derived from previously "
        "exported experimental assets. This dashboard does not "
        "retrain models or alter the original evaluation."
    )

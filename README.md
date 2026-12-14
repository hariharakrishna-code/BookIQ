# BookIQ — Intelligent Book Analytics


## Live Application

[Launch BookIQ on Streamlit Cloud](https://bookiq-lscx8gxtqfkjjjgy5d7rxl.streamlit.app/)

The deployed application is publicly accessible.
All nine application pages were successfully verified
in an incognito browser on December 9, 2026.


An interactive data science research platform for book-rating
prediction, natural language processing, content-based
recommendations, and analytical exploration.

BookIQ combines historical Book-Crossing ratings with
Open Library bibliographic metadata and book descriptions
to investigate whether textual information improves
book-level rating prediction.

## Research Question and Intended Audience

Does incorporating textual book descriptions improve
ISBN-level average explicit rating prediction beyond
structured bibliographic metadata alone?

BookIQ is intended for readers exploring similar books
and data science students and analysts examining
predictive modeling, textual representations and
model evaluation.

The observation unit is one ISBN. The prediction target
is its mean explicit rating on the original 1–10 scale.

## Development Beyond the Midterm

The earlier BookWise project focused on personalized
recommendations using user–book interactions and
collaborative filtering.

Its initial processed dataset came from an upstream
tutorial pipeline that retained users with at least
200 ratings and books with at least 50 ratings, with
duplicate interactions removed.

The final BookIQ project instead starts from the raw
Book-Crossing files and develops a separate ISBN-level
analytical workflow.

Major additions include:

- Raw-data inspection and ISBN-level rating aggregation.
- Open Library edition and work metadata enrichment.
- Description matching, cleaning and quality screening.
- Twelve structured and textual feature representations.
- Eight comparative predictive modeling experiments.
- Connected-group splitting and grouped cross-validation.
- Bootstrap uncertainty and subgroup error analysis.
- TF-IDF-based content recommendations.
- An integrated nine-page Streamlit application.

## Project Objectives

- Investigate the predictive value of book descriptions.
- Compare structured metadata and textual feature representations.
- Evaluate regression models using leakage-aware validation.
- Develop a content-based book recommendation system.
- Communicate research findings through an interactive application.

## Key Research Findings

| Metric | Result |
|---|---:|
| Analytical population | 1,130 ISBNs |
| Training population | 894 |
| Held-out testing population | 236 |
| Books with selected descriptions | 1,000 |
| Selected model | Ridge Regression |
| Text representation | TF-IDF + Truncated SVD |
| SVD components | 300 |
| Ridge alpha | 1.0 |
| Grouped cross-validation RMSE | 0.5019 |
| Held-out RMSE | 0.4837 |
| Held-out MAE | 0.3868 |
| Held-out R-squared | 0.1613 |
| RMSE improvement over training-mean baseline | 8.59% |
| Incremental NLP improvement over extended metadata | 0.49% |

### Interpretation

The selected Ridge Regression model improves held-out
prediction error relative to a training-mean baseline.

However, the incremental contribution of textual information
over extended structured metadata is modest.

The bootstrap confidence interval for the absolute RMSE
improvement is [-0.0185, 0.0228].

Because this interval includes zero, the experiment does not
establish a reliable incremental predictive benefit from NLP.

The selected model was chosen using grouped cross-validation,
rather than by optimizing performance on the held-out test set.

## Interactive Application

BookIQ provides nine integrated application pages.

| Page | Functionality |
|---|---|
| Home | Research overview and principal findings |
| Explore Books | Search, filter and inspect the analytical catalog |
| Rating Prediction | Explore stored predictions and prediction errors |
| Recommendations | Generate content-based recommendations for catalog books |
| Exploratory Data Analysis | Investigate ratings, metadata and dataset characteristics |
| Data Preparation | Examine eligibility, enrichment and quality controls |
| Feature Engineering & NLP | Explore vocabulary, feature matrices and dimensionality reduction |
| Model Performance | Compare experiments, residuals and predictive uncertainty |
| Documentation | Review methodology, limitations, provenance and references |

The application uses preserved analytical artifacts.
It does not retrain models or generate predictions for
previously unseen books during normal operation.

## Research Methodology

### 1. Data Preparation

The original Book-Crossing data contains:

| Dataset | Original records |
|---|---:|
| Books | 271,360 |
| Rating interactions | 1,149,780 |
| Users | 278,858 |

Zero-valued interactions are treated as implicit
feedback rather than numerical ratings.

The preparation workflow produced:

| Preparation stage | Records |
|---|---:|
| Raw explicit ratings | 433,671 |
| Explicit ratings matched with book metadata | 383,843 |
| Retained explicit ratings | 71,994 |
| Eligible ISBNs | 1,130 |

Each eligible ISBN has at least 30 explicit ratings.
This threshold balances the stability of the estimated
mean rating against the size of the analytical population.

The threshold is a practical analytical choice rather
than an empirically established optimum.

The target is calculated separately for each ISBN,
not by pooling ratings across identical book titles.

### 2. External Metadata Enrichment

- Match eligible ISBNs to Open Library edition records.
- Retrieve associated work-level metadata.
- Assess title and author consistency.
- Resolve conflicting metadata matches.
- Screen, clean and select eligible book descriptions.

All eligible ISBNs are retained, including books without
usable descriptions.

### 3. Leakage-Aware Experimental Design

Related ISBNs are connected using eligible work identifiers,
normalized descriptions, and normalized title-author combinations.

Connected groups are assigned to training or held-out testing
populations without group overlap.

Grouped five-fold cross-validation is used during model selection.
Learned preprocessing transformations are fitted within the
training folds.

Rating-derived predictors are excluded from the primary
predictive feature sets.

### 4. Feature Engineering

Structured features include bibliographic metadata and
derived title characteristics.

Extended metadata additionally captures description availability
and description length.

Textual representations include:

- Bag-of-Words
- Term Frequency-Inverse Document Frequency (TF-IDF)
- Truncated Singular Value Decomposition (SVD)

Text preprocessing includes normalization, tokenization,
stop-word removal and preservation of selected negation terms.

### 5. Predictive Modeling

Eight experiments compare:

| Experiment | Model and representation |
|---|---|
| E01 | Training-mean baseline |
| E02 | Ridge Regression with structured metadata |
| E03 | Ridge Regression with extended metadata |
| E04 | Ridge Regression with metadata and Bag-of-Words |
| E05 | Ridge Regression with metadata and TF-IDF |
| E06 | Ridge Regression with metadata and TF-IDF/SVD |
| E07 | Ridge Regression with TF-IDF only |
| E08 | Random Forest with extended metadata |

Evaluation includes MAE, MSE, RMSE, R-squared,
residual diagnostics, subgroup comparisons and uncertainty analysis.

### 6. Content-Based Recommendations

The recommendation system represents eligible book
descriptions using TF-IDF vectors and calculates cosine
similarity between them.

Candidates with positive similarity are ranked to return
up to five books from distinct connected groups.

The application retrieves recommendations from
precomputed similarity artifacts rather than fitting
a new text model for each query.

Recommendation candidates are filtered to exclude the query
ISBN, related books in the same connected group, and repeated
connected groups within the returned recommendation list.

| Recommendation metric | Result |
|---|---:|
| Eligible recommendation catalog | 1,000 books |
| Query success | 100.00% |
| Full top-five availability | 100.00% |
| Eligible catalog coverage | 80.20% |
| Connected-group coverage | 98.15% |
| Mean top-one cosine similarity | 0.2180 |
| Mean top-five cosine similarity | 0.1534 |

These metrics describe recommendation availability,
coverage and textual similarity. They do not establish
user preference accuracy or independently verified relevance.

## Analytical Architecture

```mermaid
flowchart TD
    A[Book-Crossing datasets] --> C[Data preparation]
    B[Open Library metadata] --> D[Metadata enrichment]
    C --> D
    D --> E[Validated analytical dataset]
    E --> F[Connected-group splitting]
    F --> G[Structured feature engineering]
    F --> H[NLP feature engineering]
    G --> I[Predictive modeling]
    H --> I
    E --> J[Content-based recommendations]
    I --> K[Evaluation and analytical exports]
    J --> K
    K --> L[BookIQ Streamlit application]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| NLP | Bag-of-Words, TF-IDF, Truncated SVD |
| Research visualization | Matplotlib, Seaborn |
| Interactive visualization | Plotly |
| Application framework | Streamlit |
| Research environment | Jupyter Notebook |
| Version control | Git and GitHub |

## Repository Structure

```text
BookIQ/
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_modeling_evaluation.ipynb
│   └── 03_raw_data_and_content_analysis.ipynb
├── streamlit_app/
│   ├── app.py
│   ├── requirements.txt
│   ├── .streamlit/
│   ├── assets/
│   ├── data/
│   ├── utils/
│   └── views/
├── docs/
│   └── licenses/
├── research_config.py
├── DATA_SOURCES.md
├── THIRD_PARTY_NOTICES.md
├── AI_DISCLOSURE.md
├── VALIDATION_REPORT.md
├── .gitignore
└── README.md
```

The public repository contains all three research
notebooks, the Streamlit source code and all 27
application data assets required for normal operation.

Raw user-level datasets, original bulk metadata dumps
and additional local research intermediates are not
included.

## Local Application Installation

Python 3.11.14 was used for isolated local application
verification. Python 3.11 is recommended for local use.

The public repository includes the analytical assets
required to run the application without retraining.

### macOS and Linux

```bash
git clone https://github.com/hariharakrishna-code/BookIQ.git
cd BookIQ/streamlit_app

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
git clone https://github.com/hariharakrishna-code/BookIQ.git
cd BookIQ/streamlit_app

py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL displayed by Streamlit, normally
http://localhost:8501.

The application reads its precomputed analytical
artifacts from `streamlit_app/data/`.

Installation and application execution were verified
in an isolated macOS ARM64 environment. The Windows
instructions are provided for convenience but were
not independently tested.

See [VALIDATION_REPORT.md](VALIDATION_REPORT.md)
for the tested environment and validation scope.

## Research Notebooks

The research is organized into two related branches.

### Earlier personalized recommendation research

**Notebook 01 — Data Preparation**

Initial dataset preparation, rating validation,
edition consolidation and exploratory analysis.

**Notebook 02 — Modeling and Evaluation**

Personalized collaborative filtering, baseline comparisons,
matrix factorization and recommendation evaluation.

### Current BookIQ content-based research

**Notebook 03 — Raw Data and Content Analysis**

Original dataset analysis, Open Library enrichment,
description processing, NLP, rating prediction,
content-based recommendations and application development.

The current Streamlit application presents the latter branch.
It does not claim to implement every earlier personalized model.

## Research Reproducibility

The shared `research_config.py` module defines
repository-relative initialization paths.

The personalized research branch requires local copies of:

```text
data/
├── clean_data.csv
├── explicit_ratings.csv
├── consolidated_ratings.csv
└── book_catalog.csv
```

The content-based research branch requires:

```text
book-crossings/
├── BX-Books.csv
├── BX-Book-Ratings.csv
└── BX-Users.csv
```

Additional Open Library metadata and intermediate research
artifacts may be required for the enrichment workflow.

Historical development cells are retained as reference
material rather than executable application-building procedures.

The initial research dependencies and notebook structures
have been validated. Full end-to-end notebook execution
has not been independently revalidated.

See [DATA_SOURCES.md](DATA_SOURCES.md) for source information.

## Application Verification

Development verification included:

- Automated rendering tests across all nine application pages.
- Interactive widget and filtering checks.
- Independent recalculation of held-out predictive metrics.
- Recommendation ranking and connected-group exclusion checks.
- Analytical summary and dataset consistency checks.
- Fresh-process verification of the standalone application.

The standalone application passed all nine page-rendering
tests with zero runtime exceptions and zero deprecated
runtime warnings in the tested development environment.

These checks establish application and exported-result
consistency, not complete independent reproduction of
every research experiment.

## Limitations

- The analytical population represents a restricted subset
  of frequently rated books.
- Historical ratings may not reflect current reader preferences.
- Book-level mean ratings summarize subjective opinions.
- External metadata and descriptions are incomplete.
- Related editions may remain imperfectly identified.
- Unigram text representations capture limited semantic context.
- Predictive performance is modest.
- The incremental NLP benefit remains statistically uncertain.
- Recommendation relevance has not been independently validated.
- Exact historical Open Library dump versions were not recorded.
- Full notebook reproducibility has not been established.
- Redistribution permissions for individual descriptions
  and certain dataset derivatives remain unresolved.

The research findings should be interpreted within these
limitations rather than generalized to all books or readers.

## Dataset Sources and Attribution

### Book-Crossing

Ziegler, C.-N., McNee, S. M., Konstan, J. A.,
and Lausen, G. (2005).

*Improving Recommendation Lists Through Topic Diversification.*

- [Original dataset information](https://dbis.informatik.uni-freiburg.de/forschung/projekte/2nd-Gen-RS/index.html)
- [Research publication](https://doi.org/10.1145/1060745.1060754)

The locally retained raw archive was verified against
all three extracted research CSV files.

Its historical download origin remains unconfirmed.

### Open Library — Internet Archive

- [Open Library](https://openlibrary.org/)
- [Bulk data documentation](https://openlibrary.org/developers/dumps)
- [Developer APIs](https://openlibrary.org/developers/api)

Open Library supplies supplementary edition-level and
work-level metadata and book descriptions.

### Earlier Cleaned Dataset and Upstream Project

Bappy Ahmed (2025).

[End-to-End-Books-Recommender-System](https://github.com/entbappy/End-to-End-Books-Recommender-System)

The initial cleaned dataset used in the earlier personalized
research branch matches the locally retained upstream dataset.

The earlier tutorial-based filtering retained users with
at least 200 ratings and books with at least 50 ratings,
with duplicate interactions removed.

The final BookIQ analytical population was constructed
separately from the raw Book-Crossing files.

The upstream software is distributed under the MIT License.
Its original copyright and license notice are preserved.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## AI Assistance

OpenAI ChatGPT (GPT-6.2 during the final development
and report preparation stages; earlier model versions
were not systematically recorded) was used to assist with:

- Writing, refining, understanding and debugging Python code.
- Developing Streamlit pages and interactive controls.
- Experimental design, statistical analysis and research calculations.
- Software testing, validation and compatibility troubleshooting.
- GitHub organization and technical documentation.
- Presentation slide development and speaking preparation.
- Written report drafting, organization and formatting.

AI generated substantial portions of code and assisted
with the preparation of project materials.

I was responsible for executing the analyses, reviewing
and understanding the generated code, making final
methodological decisions, checking analytical outputs,
interpreting the results and explaining the findings.

AI-generated code and suggestions were reviewed and
tested through local execution and analytical validation.

Further details are provided in
[AI_DISCLOSURE.md](AI_DISCLOSURE.md).

## Licensing and Data Redistribution

Third-party software notices are preserved in `docs/licenses/`.

Software licensing does not automatically grant permission
to redistribute third-party datasets or book descriptions.

Raw user-level datasets and restricted research artifacts
are excluded from public publication pending appropriate
permission and privacy review.

## Project Status

- Research analysis: completed.
- Streamlit application development: completed.
- GitHub repository publication: completed.
- Streamlit Cloud deployment: completed.
- Final presentation and peer reviews: completed.
- Written final report: completed.

The public application provides access to the preserved
analytical results without requiring model retraining.

Complete end-to-end research notebook reproduction
has not been independently established.

## Clean Environment Validation

BookIQ was successfully tested in an isolated
Python 3.11.14 environment on macOS ARM64.

| Verification | Result |
|---|---|
| Dependency installation | PASS |
| Package compatibility | PASS |
| Application pages | 9/9 |
| Interactive control coverage | 34/34 |
| Successful interaction test executions | 41 |
| Unresolved interaction failures | 0 |
| Application execution errors | 0 |
| Runtime deprecation messages | 0 |
| Protected files preserved | 51/51 |

See [VALIDATION_REPORT.md](VALIDATION_REPORT.md)
for testing methodology, results, resolved test
issues and validation limitations.

### Public Deployment Data

The public application includes all 1,130 book records,
precomputed rating predictions, recommendation similarities,
and analytical results.

Full-text book descriptions are withheld from the public
deployment pending redistribution permission. Description
availability and original research statistics are preserved.

The deployed application uses precomputed research results
and does not retrain models using the replacement messages.

## Final Notebook Portability and Research Dependencies

The three research notebooks use repository-relative
initialization through `research_config.py`.

Notebook 03 uses the centralized `OPENLIBRARY_DIR`
configuration, which resolves to:

```text
artifacts/openlibrary/
```

This local directory contains Open Library metadata,
ISBN-to-work mappings, semantic validation records,
description-selection artifacts and modeling split
assignments.

The original research intermediates are not included
in the public repository. Researchers reproducing the
analysis must regenerate or separately obtain the
required local dependencies, subject to applicable
data-use conditions.

The final portability audit corrected 19 executable
path references without changing the analytical
procedures or published analytical assets.

Historical Markdown is retained for research context.
Some historical code is archived as Markdown rather
than executable cells.

Notebook execution counts and saved outputs were
cleared during publication preparation. Consequently,
execution order cannot be established from the
published notebook metadata.

All three notebooks passed structural validation and
the final static path inspection. Complete end-to-end
execution has not been revalidated.

The deployed Streamlit application operates using its
separately prepared analytical assets and does not
require the private research intermediates.

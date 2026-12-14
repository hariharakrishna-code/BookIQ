# Data Sources and Provenance

## 1. Original Book-Crossing Dataset

BookIQ uses the Book-Crossing dataset associated with:

Ziegler, C.-N., McNee, S. M., Konstan, J. A.,
and Lausen, G. (2005).

*Improving Recommendation Lists Through Topic Diversification.*

- [Original dataset information](https://dbis.informatik.uni-freiburg.de/forschung/projekte/2nd-Gen-RS/index.html)
- [Research publication](https://doi.org/10.1145/1060745.1060754)

The final BookIQ research starts from three raw CSV files:

| File | Records |
|---|---:|
| BX-Books.csv | 271,360 |
| BX-Book-Ratings.csv | 1,149,780 |
| BX-Users.csv | 278,858 |

### Local Archive Verification

The locally retained archive contains all three raw CSV files.

- Archive size: 26,085,508 bytes.
- SHA-256:

```
adc7b47afb47c8e29e5f0b70a9816569b3367c5588064ba7a916f16e3ef5d060
```

All three extracted research CSV files were verified
against their corresponding local archive members.

A possible distribution mirror is:

https://cdn.freecodecamp.org/project-data/books/book-crossings.zip

Direct remote verification returned HTTP 403 Forbidden.
The historical download origin of the local archive
could not be confirmed.

Local archive verification establishes consistency
between the retained archive and extracted files,
not authentication against an original remote archive.

## 2. Earlier Processed Dataset

The earlier BookWise personalized recommendation
research used a processed dataset associated with:

Bappy Ahmed (2025).

[End-to-End-Books-Recommender-System](https://github.com/entbappy/End-to-End-Books-Recommender-System)

The initial clean_data.csv matches the locally retained
upstream processed dataset byte for byte.

The earlier tutorial pipeline retained users with at
least 200 ratings and books with at least 50 ratings,
with duplicate interactions removed.

The resulting earlier dataset contained 888 users.

The upstream software is distributed under the MIT
License. Its copyright and license notice are preserved
in `docs/licenses/`.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The final BookIQ analytical population was constructed
separately from the raw Book-Crossing files rather than
using this previously filtered dataset.

## 3. Final Analytical Population

The final research distinguishes explicit ratings
on the 1–10 scale from zero-valued implicit interactions.

| Preparation stage | Records |
|---|---:|
| Original rating interactions | 1,149,780 |
| Implicit interactions | 716,109 |
| Explicit ratings | 433,671 |
| Explicit ratings matched with book metadata | 383,843 |
| Retained explicit ratings | 71,994 |
| Eligible ISBNs | 1,130 |

Each eligible ISBN has at least 30 explicit ratings.

The prediction target is the mean explicit rating
calculated separately for each ISBN.

## 4. Open Library Metadata Enrichment

Open Library, a project of the Internet Archive,
provides supplementary bibliographic metadata
and book descriptions.

- [Open Library](https://openlibrary.org/)
- [Bulk data documentation](https://openlibrary.org/developers/dumps)
- [Developer APIs](https://openlibrary.org/developers/api)

Bulk metadata sources:

- Edition records:
  https://openlibrary.org/data/ol_dump_editions_latest.txt.gz
- Work records:
  https://openlibrary.org/data/ol_dump_works_latest.txt.gz

Edition and work records were assessed for consistency
with Book-Crossing ISBN, title and author information.

Descriptions were screened, cleaned and selected
according to the research quality criteria.

| Description availability | ISBNs |
|---|---:|
| Usable selected descriptions | 1,000 |
| Without usable descriptions | 130 |
| Total analytical population | 1,130 |

Books without usable descriptions remain in the
predictive modeling population.

The latest dump URLs are mutable. Exact historical
dump versions and checksums were not recorded,
which limits exact reproduction of the enrichment stage.

## 5. Public Repository and Deployment Data

The public BookIQ repository contains all 27
application data assets, including:

- The analytical catalog of 1,130 ISBNs.
- Precomputed rating predictions.
- Model evaluation and diagnostic results.
- Exploratory and feature engineering summaries.
- Recommendation similarity and evaluation artifacts.

Raw user-level datasets, original Open Library bulk
dumps and additional local research intermediates
are excluded from the public repository.

Full-text book descriptions are withheld because
redistribution permissions for individual descriptions
have not been established.

The public catalog uses replacement messages for
the 1,000 ISBNs with usable descriptions, preserving
description availability and the original research
statistics.

The application uses precomputed analytical results
and does not retrain models using these messages.

## 6. Licensing and Reproducibility

Third-party software licenses do not automatically
grant permission to redistribute datasets or
individual book descriptions.

Redistribution permissions for certain dataset
derivatives have not been independently established.

The published analytical assets support normal
Streamlit application operation without retraining.

Complete research reproduction requires additional
local datasets and intermediate artifacts.

Full end-to-end notebook execution has not been
independently revalidated.

See [README.md](README.md) for installation instructions
and [VALIDATION_REPORT.md](VALIDATION_REPORT.md)
for application testing evidence.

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

# BookIQ — Application Validation Report

## 1. Validation Overview

BookIQ was tested in a newly created isolated Python
virtual environment on macOS ARM64.

Testing verified dependency installation, application
execution and interactive functionality without relying
on previously installed development packages.

This report summarizes completed local tests.

## 2. Verified Environment

- Python: 3.11.14
- streamlit: 1.63.0
- pandas: 3.0.5
- numpy: 1.26.4
- plotly: 7.0.0

Dependencies were installed directly from the
application requirements.txt file.

## 3. Clean Environment Installation

| Verification | Result |
|---|---|
| Virtual environment creation | PASS |
| Environment isolation | PASS |
| System site-packages excluded | PASS |
| Dependency installation | PASS |
| Installed dependencies | 36 |
| Package compatibility | PASS |
| Required package imports | 4/4 |
| Analytical assets preserved | 27/27 |

No broken package requirements were reported.

## 4. Application Execution

All nine application pages were tested using
Streamlit's automated application testing framework.

| Application page | Result |
|---|---|
| Home | PASS |
| Explore Books | PASS |
| Rating Prediction | PASS |
| Recommendations | PASS |
| Exploratory Data Analysis | PASS |
| Data Preparation | PASS |
| Feature Engineering & NLP | PASS |
| Model Performance | PASS |
| Documentation | PASS |

### Execution Summary

- Application pages passed: 9/9
- Runtime exceptions: 0
- Application errors: 0
- Local view modules verified: 9/9
- Deprecation messages: 0
- Unexpected runtime diagnostics: 0
- Intentional scientific warnings: 9
- Protected files preserved: 51/51
- Execution test duration: 4.48 seconds

The scientific warnings communicate research
limitations and statistical uncertainty rather
than software execution errors.

## 5. Interactive Functionality

The initial automated interaction test discovered
34 interactive controls.

| Verification | Result |
|---|---|
| Controls discovered | 34 |
| Initial successful tests | 30 |
| Initial failed tests | 1 |
| Initially skipped controls | 3 |
| Targeted follow-up tests passed | 11/11 |
| Combined control coverage | 34/34 |
| Unresolved interaction failures | 0 |

A total of 41 successful interaction test executions
were recorded across both testing rounds.

The initial failed test involved a formatted
experiment dropdown. The automated test supplied
a display label instead of the underlying
experiment identifier.

Targeted testing verified all eight experiment
identifiers successfully.

Three initially skipped range sliders were also
verified using valid alternative ranges.

No application source changes were required.

## 6. Research and Application Integrity

SHA-256 file hashes were compared before and
after the application testing procedures.

- Protected application and research files: 51
- Protected files modified: 0
- Analytical assets modified: 0
- Application source modifications: 0
- Model retraining: None

The existing research results were preserved.

## 7. Validation Scope and Limitations

The tests establish successful local installation
and server-side application execution using the
tested Python and package versions.

They do not establish:

- Compatibility with every operating system.
- Exhaustive testing of every widget combination.
- Complete browser-level or download-button testing.
- Full end-to-end research notebook reproducibility.
- Independent recommendation relevance or satisfaction.
- Dataset redistribution permissions.
- Standalone execution without required analytical assets.

The application requires its authorized analytical
data bundle.

## 8. Conclusion

BookIQ successfully completed clean-environment
dependency installation, nine-page application
execution and interactive control smoke testing.

All 34 discovered controls were exercised successfully
after targeted follow-up verification.

No unresolved failures remained within the tested
scope, and the existing research and application
files were preserved.

---

## Final Publication Verification — December 13, 2026

This section supplements the earlier validation evidence
and records the final publication checks.

### Notebook Portability

| Verification | Result |
|---|---:|
| Notebooks structurally validated | 3/3 |
| Total notebook cells | 429 |
| Executable code cells | 206 |
| Corrected executable path references | 19 |
| Remaining detected machine-specific paths | 0 |
| Saved error outputs | 0 |
| Saved execution counts | 0 |
| Local research metadata files preserved | 18/18 |
| Published analytical assets preserved | 27/27 |

Repository-relative initialization is provided through
`research_config.py`. Open Library research intermediates
are configured under `artifacts/openlibrary/`.

The 18 local research files were verified using SHA-256
hashes and remain excluded from Git.

Historical Markdown was preserved, and some historical
code is retained as non-executable Markdown.

Notebook outputs and execution counts were cleared during
publication preparation. The absence of saved errors does
not demonstrate successful notebook execution.

### Clean-Checkout Application Verification

Tested Git commit: `937bad0`.

The application was tested using a clean committed snapshot
created with `git archive HEAD` and the previously prepared
isolated Python environment.

The dependency consistency check reported no broken
requirements. A fresh dependency installation was not
performed during this final check.

| Application page | Result |
|---|---|
| Home | Pass |
| Explore Books | Pass |
| Rating Prediction | Pass |
| Recommendations | Pass |
| Exploratory Data Analysis | Pass |
| Data Preparation | Pass |
| Feature Engineering & NLP | Pass |
| Model Performance | Pass |
| Documentation | Pass |

All nine pages passed default-state Streamlit AppTest
checks with zero application exceptions and zero errors.

Nine intentional scientific limitation warnings and
expected bare-mode ScriptRunContext diagnostics were
observed.

The clean snapshot did not contain private research
directories. All nine tested pages operated using the
published analytical assets.

### Public Deployment Data Integrity

| Verification | Result |
|---|---:|
| Published analytical assets | 27/27 |
| Unique catalog ISBNs | 1,130 |
| Books with description placeholders | 1,000 |
| Books without descriptions | 130 |
| Training books | 894 |
| Held-out testing books | 236 |
| Selected experiment | E06 |

All 27 published analytical assets matched their protected
SHA-256 hashes before and after testing.

Original research descriptions are not distributed in
the public deployment catalog.

### Final Documentation Review

The README, data source documentation and AI disclosure
were revised to clarify the research purpose, dataset
provenance, earlier tutorial filtering, analytical
methodology, AI assistance and reproduction limitations.

The documentation includes AI assistance with report
organization and formatting. Complete disclosure of
all AI contributions requires manual content review.

### Verification Scope and Remaining Limitations

- Complete end-to-end notebook execution was not revalidated.
- Historical notebook execution order remains unverified.
- External Open Library data may change over time.
- Private research intermediates are not publicly distributed.
- Full-text redistribution permissions remain unverified.
- The incremental predictive benefit of NLP remains inconclusive.
- Recommendation relevance lacks independent human evaluation.
- The final application check did not repeat every widget interaction.

No models were retrained and no published analytical
results were modified.

The application verification applies to commit `937bad0`.
Final documentation and notebook portability revisions
were prepared locally after that commit.

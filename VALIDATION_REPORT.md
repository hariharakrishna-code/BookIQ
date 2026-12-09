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

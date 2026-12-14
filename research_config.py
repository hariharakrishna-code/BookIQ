"""Repository-relative configuration for BookIQ research."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = PROJECT_DIR / "book-crossings"

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
OPENLIBRARY_DIR = ARTIFACTS_DIR / "openlibrary"

APP_DIR = PROJECT_DIR / "streamlit_app"
RESEARCH_DIR = PROJECT_DIR / "research"

for directory in [
    RESULTS_DIR,
    FIGURES_DIR,
    ARTIFACTS_DIR,
    OPENLIBRARY_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


def validate_dependencies(branch):
    """Check the local inputs required by a research branch."""

    dependencies = {
        "personalized": [
            DATA_DIR / "clean_data.csv",
            DATA_DIR / "explicit_ratings.csv",
            DATA_DIR / "consolidated_ratings.csv",
            DATA_DIR / "book_catalog.csv"
        ],
        "content": [
            RAW_DATA_DIR / "BX-Books.csv",
            RAW_DATA_DIR / "BX-Book-Ratings.csv",
            RAW_DATA_DIR / "BX-Users.csv"
        ]
    }

    if branch not in dependencies:
        raise ValueError(f"Unknown research branch: {branch}")

    missing = [
        path for path in dependencies[branch]
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing research dependencies:\n"
            + "\n".join(str(path) for path in missing)
            + "\nSee DATA_SOURCES.md."
        )

    return dependencies[branch]

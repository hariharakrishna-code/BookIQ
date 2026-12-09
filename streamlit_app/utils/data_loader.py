from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"


def get_data_path(filename):

    path = DATA_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Required application asset missing: {filename}"
        )

    return path


@st.cache_data(show_spinner=False)
def _read_csv(filename, modified_time):

    path = get_data_path(filename)

    header = pd.read_csv(path, nrows=0)

    identifier_columns = [
        column for column in header.columns
        if "isbn" in column.lower()
    ]

    dtype_mapping = {
        column: str
        for column in identifier_columns
    }

    return pd.read_csv(
        path,
        dtype=dtype_mapping
    )


def load_csv(filename):

    path = get_data_path(filename)

    return _read_csv(
        filename,
        path.stat().st_mtime_ns
    )


@st.cache_data(show_spinner=False)
def _read_json(filename, modified_time):

    with open(
        get_data_path(filename),
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def load_json(filename):

    path = get_data_path(filename)

    return _read_json(
        filename,
        path.stat().st_mtime_ns
    )


@st.cache_data(show_spinner=False)
def _read_similarity(modified_time):

    return np.load(
        get_data_path("cosine_similarity.npy"),
        allow_pickle=False
    )


def load_similarity():

    path = get_data_path("cosine_similarity.npy")

    return _read_similarity(
        path.stat().st_mtime_ns
    )


def load_catalog():

    catalog = load_csv("book_catalog.csv")

    if len(catalog) != 1130:
        raise ValueError("Unexpected catalog population.")

    if not catalog["isbn"].is_unique:
        raise ValueError("Duplicate catalog ISBNs detected.")

    return catalog


def load_recommendation_assets():

    index = load_csv("recommendation_index.csv")
    matrix = load_similarity()

    if matrix.shape != (len(index), len(index)):
        raise ValueError(
            "Recommendation index and matrix are misaligned."
        )

    if not index["isbn"].is_unique:
        raise ValueError(
            "Duplicate recommendation ISBNs detected."
        )

    return index, matrix
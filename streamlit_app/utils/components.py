from pathlib import Path
from html import escape

import streamlit as st


APP_DIR = Path(__file__).resolve().parents[1]


def apply_custom_css():

    css_path = APP_DIR / "assets" / "style.css"

    css = css_path.read_text(encoding="utf-8")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


def hero(title, subtitle, eyebrow="BOOKIQ"):

    st.markdown(
        f"""
        <div class="bookiq-hero">
            <div class="bookiq-eyebrow">
                {escape(str(eyebrow))}
            </div>
            <h1>{escape(str(title))}</h1>
            <p>{escape(str(subtitle))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def insight(message):

    st.markdown(
        f"""
        <div class="bookiq-insight">
            {escape(str(message))}
        </div>
        """,
        unsafe_allow_html=True
    )


def footer():

    st.markdown(
        """
        <div class="bookiq-footer">
            BookIQ | Intelligent Book Analytics
            <br>
            Machine Learning · NLP · Recommendations
            <br>
            Academic research and demonstration application
        </div>
        """,
        unsafe_allow_html=True
    )
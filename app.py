"""Forma's six-page customer retention workspace."""

import streamlit as st

from cri import dashboard_pages as pages

st.set_page_config(page_title="Forma | Customer Retention Intelligence", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 2.8rem;}
    [data-testid="stSidebar"] .stRadio label {padding-block: .28rem;}
    [data-testid="stMetric"] {
        border: 1px solid #DCE8E4; border-radius: .65rem; padding: .85rem 1rem;
        background: #F6F9F8;
    }
    [data-testid="stMetricValue"] {font-size: clamp(1.15rem, 2vw, 1.8rem);}
    </style>
    """,
    unsafe_allow_html=True,
)

navigation = {
    "Executive Overview": pages.executive,
    "Customer Intelligence": pages.customers,
    "Churn & Retention Intelligence": pages.churn,
    "Survival & Retention Forecasting": pages.survival,
    "Model Performance & Research": pages.research,
    "Data Quality & Methodology": pages.quality,
}
with st.sidebar:
    st.title("Forma")
    st.caption("Customer Retention Intelligence")
    st.divider()
    page = st.radio("Workspace", list(navigation))
    st.divider()
    st.caption("Fictional B2B SaaS · Fully synthetic data")

navigation[page]()

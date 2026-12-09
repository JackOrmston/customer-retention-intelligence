"""Forma's six-page customer retention workspace."""

import streamlit as st

from cri import dashboard_pages as pages

st.set_page_config(page_title="Forma | Customer Retention Intelligence", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 2.8rem; container-type: inline-size;}
    [data-testid="stSidebar"] .stRadio label {padding-block: .28rem;}
    [data-testid="stMetric"] {
        border: 1px solid #DCE8E4; border-radius: .65rem; padding: .85rem 1rem;
        background: #F6F9F8;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.05rem, 2vw, 1.8rem); font-variant-numeric: tabular-nums;
    }
    :is(button, summary, input, [role="combobox"], [tabindex]):focus-visible,
    [data-testid="stRadio"] label:has(input:focus-visible) {
        outline: 2px solid #0B7169;
        outline-offset: 2px;
    }
    @container (max-width: 740px) {
        [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]),
        .st-key-customer_filters [data-testid="stHorizontalBlock"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width: 100%; min-width: 0;}
        [data-testid="stMetric"] {padding: .7rem .75rem;}
        [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] > div {
            white-space: normal;
            overflow-wrap: anywhere;
        }
    }
    @container (max-width: 520px) {
        h1 {font-size: clamp(1.75rem, 5vw, 2.4rem);}
        [class*="st-key-responsive_"] [data-testid="stHorizontalBlock"] {
            flex-direction: column;
        }
    }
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

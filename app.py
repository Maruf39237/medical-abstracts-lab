import os
import streamlit as st

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

st.set_page_config(
    page_title="Medical Abstracts Lab",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

[data-testid="stMetric"] {
    text-align: center;
}

[data-testid="stMetricLabel"] {
    display: flex;
    justify-content: center;
    width: 100%;
}

[data-testid="stMetricValue"] {
    display: flex;
    justify-content: center;
    width: 100%;
}

[data-testid="stMetricDelta"] {
    display: flex;
    justify-content: center;
    width: 100%;
}



</style>
""", unsafe_allow_html=True)


home_page = st.Page('app_pages/home.py', title='Home', icon=':material/home:', default=True)
pred_page = st.Page('app_pages/prediction.py', title='Prediction', icon=':material/psychology:')
eda_page = st.Page('app_pages/eda.py', title='Dataset & EDA', icon=':material/analytics:')
exp_page = st.Page('app_pages/experiments.py', title='Experiments', icon=':material/science:')
res_page = st.Page('app_pages/results.py', title='Model Comparison', icon=':material/leaderboard:')
resource_page = st.Page('app_pages/resources.py', title='Resource Usage', icon=':material/memory:')
about_page = st.Page('app_pages/about.py', title='About', icon=':material/info:')

pages = [
    home_page,
    pred_page,
    eda_page,
    exp_page,
    res_page,
    resource_page,
    about_page
]

nav = st.navigation(pages, position='hidden')

with st.sidebar:

    with st.container(border=True):
        st.image(
            "static//assets//sidebar_stethoscope.png",
            # use_container_width=True,
            width='stretch'
        )
        # st.caption("Medical NLP experiment")

    st.markdown("## Medical Abstracts Lab")
    st.markdown("### NLP classification experiment")

    st.markdown("""
    1. **6 Architectures**
    2. **42 Model Variants**
    """)

    st.divider()

    for page in pages:
        st.page_link(page)

    st.divider()

    st.markdown("### Note")
    st.markdown("""
    - Educational experiment
    - Not a clinical diagnosis tool
    """)

nav.run()
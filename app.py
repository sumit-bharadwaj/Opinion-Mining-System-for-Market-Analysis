import streamlit as st
import pandas as pd

from utils.pdf_reader import load_pdf_reviews
from utils.analyzer import SmartAnalyzer
from utils.charts import (
    build_dataframe,
    sentiment_pie_chart,
    sentiment_bar_chart,
    fake_chart,
    aspect_chart,
    generate_wordcloud,
    trend_chart
)

from config import PROJECT_NAME



# Page config

st.set_page_config(
    page_title=PROJECT_NAME,
    page_icon="📊",
    layout="wide"
)


# Theme

st.markdown("""
<style>
.main-title{
    font-size:38px;
    font-weight:700;
    color:#1D4ED8;
}
.card{
    background:white;
    padding:18px;
    border-radius:14px;
    box-shadow:0 0 12px rgba(0,0,0,.08);
}
</style>
""", unsafe_allow_html=True)


# Header

st.markdown(
    f"<p class='main-title'>{PROJECT_NAME}</p>",
    unsafe_allow_html=True
)

st.caption(
    "PDF Review Intelligence using NLP + ML + Transformer"
)

st.divider()


# Sidebar

st.sidebar.title("Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

run_btn = st.sidebar.button("Analyze")


# Load analyzer

@st.cache_resource
def load_engine():
    return SmartAnalyzer()


# Analyze

if uploaded_file and run_btn:

    with st.spinner("Reading PDF..."):
        reviews = load_pdf_reviews(uploaded_file)

    st.success(
        f"{len(reviews)} reviews extracted"
    )

    engine = load_engine()

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def update_progress(current, total):
        ratio = current / total if total > 0 else 1.0
        progress_bar.progress(ratio)
        status_text.text(f"⚡ Analyzing review {current} of {total}...")

    results = engine.batch_analyze(reviews, progress_callback=update_progress)

    progress_bar.empty()
    status_text.empty()

    df = build_dataframe(results)

   
    # KPI
   
    c1, c2, c3, c4 = st.columns(4)

    positive = (
        df["sentiment"] == "Positive"
    ).sum()

    negative = (
        df["sentiment"] == "Negative"
    ).sum()

    neutral = (
        df["sentiment"] == "Neutral"
    ).sum()

    fake = (
        df["fake"] == "Fake / Spam"
    ).sum()

    c1.metric("Positive", positive)
    c2.metric("Negative", negative)
    c3.metric("Neutral", neutral)
    c4.metric("Fake Reviews", fake)

    st.divider()

    
    # Charts
   
    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            sentiment_pie_chart(df),
            use_container_width=True
        )

    with col2:
        st.plotly_chart(
            sentiment_bar_chart(df),
            use_container_width=True
        )

    col3, col4 = st.columns(2)

    with col3:
        st.plotly_chart(
            fake_chart(df),
            use_container_width=True
        )

    with col4:
        fig = aspect_chart(results)

        if fig:
            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.divider()

    
    # Trend
    
    st.subheader("Trend Analysis")

    st.plotly_chart(
        trend_chart(df),
        use_container_width=True
    )

    
    # Word cloud
    
    st.subheader("Keyword Cloud")

    wc = generate_wordcloud(results)

    if wc:
        st.pyplot(wc)

    
    # Result table
    
    st.subheader("Detailed Analysis")

    detailed_rows = []

    for item in results:
        detailed_rows.append({
            "Review":
                item["review"],

            "Final Sentiment":
                item["final"]["final_sentiment"],

            "Confidence":
                item["final"]["confidence"],

            "Model":
                item["final"]["source"],

            "Fake Detection":
                item["fake_detection"]["label"],

            "Aspects":
                str(item["aspects"])
        })

    result_df = pd.DataFrame(
        detailed_rows
    )

    st.dataframe(
        result_df,
        use_container_width=True
    )

   
    # Download CSV
    
    csv = result_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Report",
        csv,
        "analysis_report.csv",
        "text/csv"
    )

else:
    st.info(
        "Upload a PDF and click Analyze"
    )
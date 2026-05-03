from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from wordcloud import WordCloud



# Convert analysis result -> dataframe

def build_dataframe(results):
    rows = []

    for item in results:
        rows.append({
            "review": item["review"],
            "sentiment":
                item["final"]["final_sentiment"],
            "confidence":
                item["final"]["confidence"],
            "model":
                item["final"]["source"],
            "fake":
                item["fake_detection"]["label"]
        })

    return pd.DataFrame(rows)



# Pie chart

def sentiment_pie_chart(df):
    counts = (
        df["sentiment"]
        .value_counts()
        .reset_index()
    )

    counts.columns = [
        "Sentiment",
        "Count"
    ]

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        title="Sentiment Distribution"
    )

    return fig



# Bar chart

def sentiment_bar_chart(df):
    counts = (
        df["sentiment"]
        .value_counts()
        .reset_index()
    )

    counts.columns = [
        "Sentiment",
        "Count"
    ]

    fig = px.bar(
        counts,
        x="Sentiment",
        y="Count",
        title="Sentiment Count"
    )

    return fig



# Fake review chart

def fake_chart(df):
    counts = (
        df["fake"]
        .value_counts()
        .reset_index()
    )

    counts.columns = [
        "Type",
        "Count"
    ]

    fig = px.bar(
        counts,
        x="Type",
        y="Count",
        title="Fake Review Detection"
    )

    return fig



# Aspect chart

def aspect_chart(results):
    aspect_counter = Counter()

    for item in results:
        aspects = item["aspects"]

        for aspect in aspects.keys():
            aspect_counter[aspect] += 1

    if not aspect_counter:
        return None

    df = pd.DataFrame({
        "Aspect":
            list(aspect_counter.keys()),
        "Count":
            list(aspect_counter.values())
    })

    fig = px.bar(
        df,
        x="Aspect",
        y="Count",
        title="Aspect Frequency"
    )

    return fig



# Word cloud

def generate_wordcloud(results):
    text = ""

    for item in results:
        text += item["review"] + " "

    if not text.strip():
        return None

    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white"
    ).generate(text)

    fig = plt.figure(
        figsize=(12, 6)
    )

    plt.imshow(
        wc,
        interpolation="bilinear"
    )

    plt.axis("off")

    return fig



# Trend chart

def trend_chart(df):
    df = df.copy()

    df["index"] = range(
        1,
        len(df) + 1
    )

    sentiment_score = {
        "Negative": -1,
        "Neutral": 0,
        "Positive": 1
    }

    df["score"] = (
        df["sentiment"]
        .map(sentiment_score)
    )

    fig = px.line(
        df,
        x="index",
        y="score",
        title="Sentiment Trend"
    )

    return fig
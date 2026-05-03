import os

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

SAVED_MODEL_DIR = os.path.join(
    MODEL_DIR,
    "saved_model"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports"
)

REVIEWS_DATA = os.path.join(
    DATASET_DIR,
    "reviews.csv"
)

FAKE_REVIEWS_DATA = os.path.join(
    DATASET_DIR,
    "fake_reviews.csv"
)
FAKE_REVIEW_DATA = FAKE_REVIEWS_DATA

ML_MODEL_PATH = os.path.join(
    SAVED_MODEL_DIR,
    "sentiment_ml.pkl"
)

TFIDF_PATH = os.path.join(
    SAVED_MODEL_DIR,
    "tfidf.pkl"
)

FAKE_MODEL_PATH = os.path.join(
    SAVED_MODEL_DIR,
    "fake_model.pkl"
)

TRANSFORMER_MODEL = (
    "distilbert-base-multilingual-cased"
)

PROJECT_NAME = (
    "Opinion Mining System for Market Analysis"
)

# auto-create folders
for folder in [
    DATASET_DIR,
    MODEL_DIR,
    SAVED_MODEL_DIR,
    REPORT_DIR
]:
    if not os.path.exists(folder):
        os.makedirs(folder)
        
SENTIMENT_LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

FAKE_LABELS = {
    0: "Genuine",
    1: "Fake"
}

MAX_ASPECTS = 10
MIN_WORD_LENGTH = 3
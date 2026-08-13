import re
import string
import emoji
import nltk
import spacy

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


from functools import lru_cache

_nlp = None
_all_stopwords = None

def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm", disable=["ner"])
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm", disable=["ner"])
    return _nlp

def get_stopwords():
    global _all_stopwords
    if _all_stopwords is None:
        for res in ["punkt", "punkt_tab", "stopwords"]:
            try:
                nltk.download(res, quiet=True)
            except Exception:
                pass
        try:
            from nltk.corpus import stopwords
            english_stopwords = set(stopwords.words("english"))
        except Exception:
            english_stopwords = set()

        hinglish_stopwords = {
            "hai", "tha", "thi", "the",
            "ka", "ki", "ke",
            "bahut", "bohot",
            "ye", "woh", "iska",
            "uska", "mera", "teri",
            "kuch", "nahi"
        }
        _all_stopwords = english_stopwords.union(hinglish_stopwords)
    return _all_stopwords


# Hinglish normalization

NORMALIZATION_MAP = {
    "accha": "good",
    "acha": "good",
    "mast": "excellent",
    "badhiya": "excellent",
    "awesome": "excellent",
    "fresh": "excellent",
    "tasty": "excellent",

    "bekar": "bad",
    "bakwas": "bad",
    "ghatiya": "bad",
    "faltu": "bad",
    "rude": "bad",
    "dirty": "bad",
    "stale": "bad",
    "weak": "bad",
    "poor": "bad",
    "cold": "bad",
    "late": "bad",
    "slow": "bad",

    "thik": "okay",
    "thikthak": "average",

    "jaldi": "fast",
    "bahut": "very",
    "paisa vasool": "value"
}


# Remove emoji

def remove_emoji(text):
    return emoji.replace_emoji(text, replace='')


# Clean text

def clean_text(text):
    text = str(text).lower()

    text = remove_emoji(text)

    # remove URLs
    text = re.sub(r"http\\S+|www\\S+", "", text)

    # remove numbers
    text = re.sub(r"\\d+", "", text)

    # remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # extra spaces
    text = re.sub(r"\\s+", " ", text).strip()

    return text


# Normalize Hinglish

def normalize_text(text):
    for old_word, new_word in NORMALIZATION_MAP.items():
        text = text.replace(old_word, new_word)

    return text


# Tokenize

def tokenize_text(text):
    return word_tokenize(text)


# Remove stopwords

def remove_stopwords(tokens):
    sw = get_stopwords()
    return [
        word for word in tokens
        if word not in sw
        and len(word) > 2
    ]


# Lemmatization

def lemmatize_text(tokens):
    nlp_model = get_nlp()
    doc = nlp_model(" ".join(tokens))

    lemmas = [
        token.lemma_
        for token in doc
        if token.lemma_ != "-PRON-"
    ]

    return lemmas


# Full pipeline

@lru_cache(maxsize=4096)
def preprocess_text(text):
    text = clean_text(text)
    text = normalize_text(text)

    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_text(tokens)

    return " ".join(tokens)


# Test

if __name__ == "__main__":
    sample = "Battery mast hai 🔥 but camera bakwas hai!!"

    print("Original:", sample)
    print("Processed:", preprocess_text(sample))
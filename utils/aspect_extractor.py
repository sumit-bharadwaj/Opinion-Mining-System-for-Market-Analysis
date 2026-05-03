from collections import Counter
from textblob import TextBlob
import spacy

from utils.preprocess import preprocess_text

nlp = spacy.load("en_core_web_sm")


POSITIVE_WORDS = {
    "good",
    "excellent",
    "awesome",
    "great",
    "smooth",
    "value",
    "premium",
    "fast",
    "fresh",
    "tasty",
    "amazing",
    "clean",
    "best",
    "nice",
    "polite",
    "comfortable",
    "reliable",
    "strong"
}

NEGATIVE_WORDS = {
    "bad",
    "poor",
    "late",
    "damage",
    "lag",
    "heat",
    "issue",
    "weak",
    "dirty",
    "slow",
    "stale",
    "cold",
    "rude",
    "high",
    "expensive",
    "worst",
    "terrible",
    "awful",
    "bakwas",
    "bekar",
    "ghatiya",
    "faltu"
}


class AspectExtractor:
    def __init__(self):
        pass

    # auto detect nouns
    def detect_aspects(self, text):
        processed = preprocess_text(text)

        doc = nlp(processed)

        nouns = []

        for token in doc:
            if token.pos_ in ["NOUN", "PROPN"]:
                if len(token.text) > 2:
                    nouns.append(token.text.lower())

        common = Counter(nouns).most_common(10)

        return [word for word, _ in common]

    # sentiment
    def get_sentiment(self, text):
        processed = preprocess_text(text)

        score = TextBlob(processed).sentiment.polarity

        tokens = processed.split()

        for token in tokens:
            if token in POSITIVE_WORDS:
                score += 0.3

            if token in NEGATIVE_WORDS:
                score -= 0.3

        if score > 0.2:
            return "Positive"

        elif score < -0.2:
            return "Negative"

        return "Neutral"

    # analyze
    def analyze(self, review):
        aspects = self.detect_aspects(review)

        if not aspects:
            return {
                "General": self.get_sentiment(review)
            }

        result = {}

        for aspect in aspects:
            result[aspect] = self.get_sentiment(review)

        return result

    # batch
    def batch_analyze(self, reviews):
        all_results = []

        for review in reviews:
            result = self.analyze(review)

            all_results.append({
                "review": review,
                "aspects": result
            })

        return all_results


if __name__ == "__main__":
    model = AspectExtractor()

    sample = (
        "Pizza tasty tha but "
        "delivery slow thi and "
        "price high tha"
    )

    print(model.analyze(sample))
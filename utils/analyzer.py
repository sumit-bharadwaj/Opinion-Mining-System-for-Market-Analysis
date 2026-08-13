import os
import joblib

from config import (
    ML_MODEL_PATH,
    TFIDF_PATH
)

from utils.preprocess import preprocess_text
from utils.fake_detector import FakeReviewDetector
from utils.aspect_extractor import AspectExtractor


LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


class SmartAnalyzer:
    def __init__(self):
        self.ml_model = None
        self.vectorizer = None

        self.fake_detector = FakeReviewDetector()
        self.aspect_extractor = AspectExtractor()

        self.load_ml_model()

    # load ML model
    def load_ml_model(self):
        if os.path.exists(ML_MODEL_PATH):
            self.ml_model = joblib.load(
                ML_MODEL_PATH
            )

            self.vectorizer = joblib.load(
                TFIDF_PATH
            )

            print("ML model loaded.")

    # predict using ML
    def predict_ml(self, text):
        if self.ml_model is None:
            return {
                "sentiment": "Unknown",
                "confidence": 0
            }

        processed = preprocess_text(text)

        vec = self.vectorizer.transform(
            [processed]
        )

        pred = self.ml_model.predict(vec)[0]

        probs = self.ml_model.predict_proba(vec)[0]

        conf = probs[pred]

        return {
            "sentiment": LABEL_MAP[pred],
            "confidence": round(conf * 100, 2)
        }

    # full analyze
    def analyze(self, review):
        ml_result = self.predict_ml(review)

        fake_result = (
            self.fake_detector.predict(review)
        )

        aspect_result = (
            self.aspect_extractor.analyze(review)
        )

        final_result = {
            "final_sentiment":
                ml_result["sentiment"],
            "confidence":
                ml_result["confidence"],
            "source":
                "ML + Dynamic Aspect"
        }

        return {
            "review": review,
            "ml": ml_result,
            "transformer": {
                "sentiment": "Skipped",
                "confidence": 0
            },
            "final": final_result,
            "fake_detection": fake_result,
            "aspects": aspect_result
        }

    # batch analyze
    def batch_analyze(self, reviews, progress_callback=None):
        results = []
        total = len(reviews)
        for idx, review in enumerate(reviews):
            results.append(self.analyze(review))
            if progress_callback:
                progress_callback(idx + 1, total)
        return results


if __name__ == "__main__":
    analyzer = SmartAnalyzer()

    sample = (
        "Burger stale tha "
        "aur taste poor tha"
    )

    result = analyzer.analyze(sample)

    print(result)
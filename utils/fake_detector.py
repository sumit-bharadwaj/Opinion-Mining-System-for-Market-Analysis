import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import (
    FAKE_REVIEW_DATA,
    FAKE_MODEL_PATH,
    FAKE_LABELS
)

from utils.preprocess import preprocess_text


class FakeReviewDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2)
        )

        self.model = LogisticRegression(
            max_iter=1000
        )

        self.is_trained = False

    
    # Train model
   
    def train(self):
        df = pd.read_csv(FAKE_REVIEW_DATA)

        X = df["review"].apply(preprocess_text)
        y = df["label"]

        X_vec = self.vectorizer.fit_transform(X)

        self.model.fit(X_vec, y)

        os.makedirs(
            os.path.dirname(FAKE_MODEL_PATH),
            exist_ok=True
        )

        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "model": self.model
            },
            FAKE_MODEL_PATH
        )

        self.is_trained = True

        print("Fake review model trained.")

    
    # Load model
    
    def load(self):
        if os.path.exists(FAKE_MODEL_PATH):
            data = joblib.load(FAKE_MODEL_PATH)

            self.vectorizer = data["vectorizer"]
            self.model = data["model"]

            self.is_trained = True
            return True

        return False

   
    # Predict
    
    def predict(self, text):
        if not self.is_trained:
            loaded = self.load()

            if not loaded:
                self.train()

        processed = preprocess_text(text)

        vec = self.vectorizer.transform([processed])

        pred = self.model.predict(vec)[0]

        prob = self.model.predict_proba(vec)[0].max()

        return {
            "label": FAKE_LABELS[pred],
            "score": round(prob * 100, 2)
        }

   
    # Batch predict
   
    def batch_predict(self, reviews):
        results = []

        for review in reviews:
            result = self.predict(review)

            results.append({
                "review": review,
                "prediction": result["label"],
                "confidence": result["score"]
            })

        return results



# Test

if __name__ == "__main__":
    detector = FakeReviewDetector()

    sample1 = "Best best best buy now"
    sample2 = "Battery backup is good"

    print(detector.predict(sample1))
    print(detector.predict(sample2))
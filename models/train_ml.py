import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import REVIEWS_DATA, ML_MODEL_PATH, TFIDF_PATH
from utils.preprocess import preprocess_text


class SentimentMLTrainer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )

        self.model = LogisticRegression(
            max_iter=1000
        )

    def load_data(self):
        df = pd.read_csv(REVIEWS_DATA)

        X = df["review"].astype(str)
        y = df["label"]

        X = X.apply(preprocess_text)

        return X, y

    def train(self):
        X, y = self.load_data()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        self.model.fit(X_train_vec, y_train)

        preds = self.model.predict(X_test_vec)

        accuracy = accuracy_score(y_test, preds)

        print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
        print("\nClassification Report:")
        print(classification_report(y_test, preds))

        self.save()

    def save(self):
        joblib.dump(self.model, ML_MODEL_PATH)
        joblib.dump(self.vectorizer, TFIDF_PATH)

        print("\nML model saved successfully.")

    def predict(self, text):
        processed = preprocess_text(text)

        vec = self.vectorizer.transform([processed])

        pred = self.model.predict(vec)[0]
        probs = self.model.predict_proba(vec)[0]

        confidence = max(probs)

        label_map = {
            0: "Negative",
            1: "Neutral",
            2: "Positive"
        }

        return {
            "sentiment": label_map[pred],
            "confidence": round(confidence * 100, 2)
        }


if __name__ == "__main__":
    trainer = SentimentMLTrainer()
    trainer.train()

    sample = "Battery mast hai but camera bakwas hai"

    print("\nPrediction:")
    print(trainer.predict(sample))
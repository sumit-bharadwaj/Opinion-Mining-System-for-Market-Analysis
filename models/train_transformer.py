import os
import torch
import pandas as pd

from sklearn.model_selection import train_test_split

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

from datasets import Dataset

from config import (
    REVIEWS_DATA,
    SAVED_MODEL_DIR,
    TRANSFORMER_MODEL
)


LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


class TransformerTrainer:
    def __init__(self):
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print("Using device:", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            TRANSFORMER_MODEL
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                TRANSFORMER_MODEL,
                num_labels=3
            )
            .to(self.device)
        )

   
    # tokenize
   
    def tokenize_function(self, examples):
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

   
    # load dataset
    
    def load_data(self):
        df = pd.read_csv(REVIEWS_DATA)

        df = df.rename(
            columns={
                "review": "text",
                "label": "labels"
            }
        )

        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df["labels"]
        )

        train_ds = Dataset.from_pandas(train_df)
        test_ds = Dataset.from_pandas(test_df)

        train_ds = train_ds.map(
            self.tokenize_function,
            batched=True
        )

        test_ds = test_ds.map(
            self.tokenize_function,
            batched=True
        )

        return train_ds, test_ds

    
    # train
    
    def train(self):
        train_ds, test_ds = self.load_data()

        training_args = TrainingArguments(
            output_dir="./results",
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_dir="./logs",
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=3,
            weight_decay=0.01,
            learning_rate=2e-5,
            load_best_model_at_end=True
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=test_ds
        )

        trainer.train()

        model_path = os.path.join(
            SAVED_MODEL_DIR,
            "transformer_model"
        )

        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)

        print("Transformer model saved.")

    
    # predict
    
    def predict(self, text):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        pred = torch.argmax(
            outputs.logits,
            dim=1
        ).item()

        probs = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

        confidence = probs[pred].item()

        return {
            "sentiment": LABEL_MAP[pred],
            "confidence": round(confidence * 100, 2)
        }


if __name__ == "__main__":
    trainer = TransformerTrainer()

    # trainer.train()

    sample = "Phone mast hai but battery weak hai"

    print(
        trainer.predict(sample)
    )
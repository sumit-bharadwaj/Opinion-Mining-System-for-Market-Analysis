Opinion Mining System for Market Analysis

## Overview

The **Opinion Mining System for Market Analysis** is an intelligent review analysis platform developed using **Natural Language Processing (NLP)** and **Machine Learning (ML)** techniques. The system is designed to analyze customer reviews, classify sentiment, detect fake reviews, and extract important aspects from review text automatically.

This project helps businesses understand customer opinions in a faster, smarter, and more efficient way by converting raw review text into meaningful insights.

## Features

PDF Review Upload:- for bulk review analysis
Automatic Text Extraction:- from uploaded PDF files
Text Preprocessing:- using NLP techniques
Sentiment Analysis:- (Positive / Negative / Neutral)
Fake Review Detection:- (Genuine / Fake)
Dynamic Aspect Extraction:- (Automatic keyword/topic detection)
Interactive Dashboard:- with charts and analytics
Downloadable CSV Report:- for result export

## Technologies Used

* Python
* NLTK
* spaCy
* TextBlob
* Scikit-learn
* PyTorch**
* Transformers
* Pandas
* Matplotlib
* Plotly
* WordCloud
* Streamlit

## Project Structure

Opinion Mining System for Market Analysis/
│── app.py
│── config.py
│── requirements.txt
│── README.md
│
├── dataset/
│   ├── reviews.csv
│   └── fake_reviews.csv
│
├── models/
│   ├── saved_model/
│   ├── train_ml.py
│   └── train_transformer.py
│
├── utils/
│   ├── preprocess.py
│   ├── pdf_reader.py
│   ├── fake_detector.py
│   ├── aspect_extractor.py
│   ├── analyzer.py
│   └── charts.py
│
└── reports/

## Workflow

1. Upload PDF file containing customer reviews
2. Extract review text from PDF
3. Clean and preprocess text
4. Perform feature extraction
5. Analyze sentiment
6. Detect fake reviews
7. Extract important aspects automatically
8. Generate dashboard and reports

## How to Run

Install dependencies:

python -m pip install -r requirements.txt

Run application:

streamlit run app.py

Open browser:

http://localhost:8501

## Applications

* Product Review Analysis
* Restaurant Feedback Analysis
* Hotel Review Mining
* Cloud Service Review Analysis
* Customer Satisfaction Monitoring
* Market Trend Understanding

## Future Improvements

* Real-time review streaming
* Multi-language support
* Advanced Transformer fine-tuning
* Voice review analysis
* Cloud deployment support

## Author

Sumit Bharadwaj
Project: Opinion Mining System for Market Analysis

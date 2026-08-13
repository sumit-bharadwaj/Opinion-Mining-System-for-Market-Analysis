## 🌐 Live Demo
Check out the deployed app here: https://opinion-mining-system-for-market-analysis.streamlit.app/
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

## How to Run & Deploy

### 1. Run Locally
```bash
# Install dependencies
python -m pip install -r requirements.txt

# Launch Streamlit app
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

### 2. Deploy to Streamlit Community Cloud (Free Cloud Hosting)
1. Push your repository to **GitHub**:
   ```bash
   git add .
   git commit -m "Prepare for Streamlit deployment"
   git push origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Click **"New app"**.
4. Select your Repository (`Opinion-Mining-System-for-Market-Analysis`), Branch (`main`), and Main file path (`app.py`).
5. Click **"Deploy!"**. Your app will be live with a public URL in seconds!

---

### 3. Deploy on Hugging Face Spaces
1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **"Create new Space"**.
2. Choose **Streamlit** as the Space SDK.
3. Push your repository files (`app.py`, `config.py`, `requirements.txt`, `models/`, `utils/`, `dataset/`) to the Hugging Face Space repository.
4. Hugging Face will automatically build and launch your Streamlit app!

---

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


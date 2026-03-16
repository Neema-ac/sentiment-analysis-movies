# 🎬 CineScope — Movie Review Sentiment Analyzer

A sentiment analysis system for movie reviews built with Python and Streamlit.

## Features
- Analyses English, Swahili, and Sheng movie reviews
- Multiple ML models: Naive Bayes, SVM, and BERT transformer
- Aspect-level sentiment (acting, plot, visuals, soundtrack)
- TMDB movie poster integration
- Web scraping from IMDb and Letterboxd
- Sentiment trends over time

## Setup

### 1. Install dependencies
pip install -r requirements.txt

### 2. Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

### 3. Add datasets to data/ folder
- IMDB Dataset.csv
- swahili.csv
- swahili-twitter-sentiment-analysis.csv
- sheng_movie_reviews_dataset.csv

### 4. Train models
python train.py

### 5. Run the app
streamlit run app.py

## Project Structure
sentiment_analysis_movies/
├── app.py
├── train.py
├── train_bert.py
├── data/
├── models/          ← created after training
└── utils/
    ├── model.py
    ├── preprocessor.py
    ├── decorators.py
    ├── aspects.py
    ├── database.py
    ├── scraper.py
    └── sheng_dict.py

## Built for
CPP 4201 — Advanced Python Programming
```

---

## Step 5 — Create `requirements.txt`
Create this file in your root folder so others can install dependencies easily:
```
streamlit
scikit-learn
nltk
pandas
matplotlib
plotly
requests
beautifulsoup4
wordcloud
transformers
torch
datasets
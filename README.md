# US Election Sentiment Predictor
### ML Mini Project — Logistic Regression + TF-IDF

## What It Does
Classifies political text (tweets, headlines, statements) as:
- Democrat-leaning
- Republican-leaning
- Neutral

## Setup & Run

1. Install dependencies:
   pip install -r requirements.txt

2. Run the app:
   python app.py

3. Open browser: http://localhost:5000

## Project Structure
  app.py              - Flask backend + prediction routes
  train_model.py      - Retrain model from scratch
  requirements.txt    - Python dependencies
  model/
    election_tweets.csv  - Training dataset (60 labeled samples)
    model.pkl            - Trained Logistic Regression model
    vectorizer.pkl       - TF-IDF vectorizer
  templates/
    index.html           - Frontend UI

## Features
- Single text analysis with probability bars
- Batch analysis with summary stats + visual breakdown
- Quick example chips for instant demo
- Keyboard shortcut: Ctrl+Enter to analyze

## Tech Stack
  Backend:  Python, Flask
  ML:       scikit-learn Logistic Regression
  Features: TF-IDF (bigrams, 500 features)
  Frontend: HTML, CSS, Vanilla JS

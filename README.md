# Fake News Detector

This is a machine learning project to detect fake news using natural language processing.

## Project Structure

- `app.py`: Streamlit web application for user interaction.
- `model.py`: Script to train the machine learning model.
- `fake_news_model.pkl`: Saved trained model.
- `tfidf_vectorizer.pkl`: Saved TF-IDF vectorizer.
- `dataset/news.csv`: Dataset containing news articles and labels.

## Installation

1. Install dependencies: `pip install streamlit scikit-learn pandas`

2. Run the model training: `python model.py`

3. Run the app: `streamlit run app.py`

## Usage

Enter a news article in the text area and click "Predict" to check if it's fake or real.
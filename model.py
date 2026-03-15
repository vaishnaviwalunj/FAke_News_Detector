import pandas as pd
import numpy as np
import re
import pickle
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# ── 1. Load Dataset ──────────────────────────────────────────
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

fake["label"] = 0   # 0 = Fake
real["label"] = 1   # 1 = Real

# Combine both
df = pd.concat([fake, real], ignore_index=True)
df = df[["title", "text", "label"]]
df["content"] = df["title"] + " " + df["text"]
df.dropna(inplace=True)

# ── 2. Clean Text ─────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["cleaned"] = df["content"].apply(clean_text)

# ── 3. Train/Test Split ───────────────────────────────────────
X = df["cleaned"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 4. TF-IDF Vectorizer ──────────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ── 5. Train Model ────────────────────────────────────────────
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# ── 6. Evaluate ───────────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print(classification_report(y_test, y_pred))

# ── 7. Save Model & Vectorizer ────────────────────────────────
with open("fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("✅ Model and Vectorizer saved successfully!")
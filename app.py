import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# ── Load Model & Vectorizer ───────────────────────────────────
model  = pickle.load(open("fake_news_model.pkl", "rb"))
tfidf  = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# ── Clean Text Function ───────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop_words = set(stopwords.words('english'))
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

# ── Streamlit UI ──────────────────────────────────────────────
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Header
st.title("📰 Fake News Detector")
st.markdown("### Using NLP & Machine Learning")
st.markdown("Enter a news headline or article below to check if it's **Real or Fake**.")
st.markdown("---")

# Input Box
user_input = st.text_area("📝 Paste News Text Here", height=200, placeholder="Enter news headline or full article...")

# Detect Button
if st.button("🔍 Detect News", use_container_width=True):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some news text first!")
    else:
        cleaned    = clean_text(user_input)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        confidence = model.predict_proba(vectorized)[0]

        st.markdown("---")
        st.markdown("## 🎯 Result")

        if prediction == 1:
            st.success("✅ This news appears to be **REAL**")
        else:
            st.error("🚨 This news appears to be **FAKE**")

        # Confidence Scores
        st.markdown("### 📊 Confidence Score")
        col1, col2 = st.columns(2)
        col1.metric(label="🟢 Real News", value=f"{confidence[1]*100:.1f}%")
        col2.metric(label="🔴 Fake News", value=f"{confidence[0]*100:.1f}%")

        # Progress Bars
        st.markdown("**Real News Probability**")
        st.progress(float(confidence[1]))
        st.markdown("**Fake News Probability**")
        st.progress(float(confidence[0]))

st.markdown("---")
st.markdown("*Built with Python, Scikit-learn, NLTK & Streamlit*")
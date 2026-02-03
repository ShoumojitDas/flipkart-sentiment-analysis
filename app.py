import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("models/sentiment_model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))

st.set_page_config(page_title="Flipkart Sentiment Analysis")

st.title("🛒 Flipkart Product Review Sentiment Analysis")

review = st.text_area("Enter a customer review:")

if st.button("Analyze Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review text.")
    else:
        vector = tfidf.transform([review])
        prediction = model.predict(vector)[0]

        if prediction == "positive":
            st.success("😊 Positive Review")
        else:
            st.error("😠 Negative Review")

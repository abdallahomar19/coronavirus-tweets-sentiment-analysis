import json
import pickle
import re
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import emoji
import contractions
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Sentiment Analysis", layout="centered")

@st.cache_resource
def load_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    negations = {"not", "no", "nor", "never"}
    stop_words = set(stopwords.words("english")) - negations
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer

stop_words, lemmatizer = load_nltk()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(tokens)

@st.cache_resource
def load_keras_artifacts():
    with open("saved_models/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open("saved_models/keras_tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    with open("saved_models/sequence_config.json", "r") as f:
        cfg = json.load(f)
    lstm_model = tf.keras.models.load_model("saved_models/lstm_model.keras")
    rnn_model = tf.keras.models.load_model("saved_models/rnn_model.keras")
    return le, tok, cfg["max_len"], lstm_model, rnn_model

@st.cache_resource
def load_bert_artifacts():
    path = "saved_models/bert_sentiment_model"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return tok, model

le, keras_tok, max_len, lstm_model, rnn_model = load_keras_artifacts()
bert_tok, bert_model = load_bert_artifacts()

st.title("Tweet Sentiment Analysis")
tweet = st.text_area("Enter a tweet or any text", height=120)
model_choice = st.selectbox("Choose a model", ["DistilBERT", "LSTM / BiLSTM", "Simple RNN (Optional)"])

if st.button("Predict"):
    if not tweet.strip():
        st.warning("Please enter some text.")
    else:
        if model_choice == "DistilBERT":
            inputs = bert_tok(tweet, return_tensors="pt", truncation=True, padding=True, max_length=128)
            with torch.no_grad():
                logits = bert_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).numpy()[0]
        else:
            cleaned = clean_text(tweet)
            seq = keras_tok.texts_to_sequences([cleaned])
            padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
            if model_choice == "LSTM / BiLSTM":
                probs = lstm_model.predict(padded, verbose=0)[0]
            else:
                probs = rnn_model.predict(padded, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = le.inverse_transform([pred_idx])[0]
        confidence = float(probs[pred_idx])

        st.subheader(f"Predicted Sentiment: {pred_label}")
        st.write(f"Confidence: {confidence:.4f}")
        prob_dict = {str(cls): float(p) for cls, p in zip(le.classes_, probs)}
        st.json(prob_dict)

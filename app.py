import json, pickle, re, html
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import emoji, contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

st.set_page_config(page_title="Tweet Sentiment Analyzer", page_icon="💬", layout="centered")
st.title("💬 COVID-19 Tweet Sentiment Analyzer")
st.write("Compare predictions from a trained BiLSTM and DistilBERT model.")

MODEL_DIR = Path("saved_models")
@st.cache_resource
def load_lstm():
    model = tf.keras.models.load_model(MODEL_DIR / "lstm_model.keras")
    with open(MODEL_DIR / "keras_tokenizer.pkl", "rb") as f: tokenizer = pickle.load(f)
    with open(MODEL_DIR / "label_encoder.pkl", "rb") as f: encoder = pickle.load(f)
    config = json.loads((MODEL_DIR / "sequence_config.json").read_text(encoding="utf-8"))
    return model, tokenizer, encoder, config

@st.cache_resource
def load_bert():
    folder = MODEL_DIR / "distilbert_sentiment_model"
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return tok, model, device

@st.cache_resource
def get_text_tools():
    for r in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(r, quiet=True)
    return set(stopwords.words("english")) - {"no", "nor", "not"}, WordNetLemmatizer()

def clean_text(text):
    stops, lemma = get_text_tools()
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.replace_emoji(text, replace=" ")
    text = contractions.fix(text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(lemma.lemmatize(w) for w in text.split() if w not in stops and len(w)>1)

model_choice = st.selectbox("Choose model", ["BiLSTM", "DistilBERT"])
tweet = st.text_area("Enter a tweet or any text", height=150,
                     placeholder="I am feeling hopeful about the future...")
if st.button("Predict sentiment", type="primary", use_container_width=True):
    if not tweet.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            if model_choice == "BiLSTM":
                model, tokenizer, encoder, cfg = load_lstm()
                seq = tokenizer.texts_to_sequences([clean_text(tweet)])
                padded = pad_sequences(seq, maxlen=cfg["max_len"], padding="post", truncating="post")
                probs = model.predict(padded, verbose=0)[0]
                names = list(encoder.classes_)
            else:
                tok, model, device = load_bert()
                inputs = tok(tweet, return_tensors="pt", truncation=True, padding="max_length",
                             max_length=128).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(**inputs).logits, dim=1).cpu().numpy()[0]
                names = [model.config.id2label.get(i, str(i)) for i in range(len(probs))]
            idx = int(np.argmax(probs))
            st.subheader(f"Predicted sentiment: {names[idx]}")
            st.metric("Confidence", f"{probs[idx]*100:.2f}%")
            st.write("Class probabilities")
            st.bar_chart({names[i]: float(probs[i]) for i in range(len(probs))})
        except FileNotFoundError:
            st.error("Model files are missing. Run the notebook through the model-saving cells first.")
        except Exception as e:
            st.exception(e)

st.caption("Predictions are model estimates, not guaranteed interpretations of sarcasm or ambiguous language.")

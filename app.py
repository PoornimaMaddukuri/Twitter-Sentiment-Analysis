import streamlit as st
import numpy as np
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download NLTK data (run once)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# NLP tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Load trained model and tokenizer
model = load_model('sentiment_lstm_model.keras')
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_SEQUENCE_LENGTH = 500

# Preprocessing function: Lowercasing, removing noise, lemmatization, stemming
def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(lemmatizer.lemmatize(word)) for word in tokens]
    return ' '.join(tokens)

# Predict sentiment
def predict_sentiment(text):
    cleaned_text = preprocess(text)
    seq = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH)
    pred = model.predict(padded)[0][0]
    return "Positive 😊" if pred >= 0.5 else "Negative 😠"

# Custom HTML & CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(135deg, #f0f8ff, #e0f7fa);
    }

    .main-container {
        max-width: 700px;
        margin: auto;
        background: #fff;
        padding: 40px;
        margin-top: 60px;
        border-radius: 20px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
        animation: fadeIn 1s ease-in-out;
    }

    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(20px);}
        to {opacity: 1; transform: translateY(0);}
    }

    .title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #0077b6;
        text-align: center;
        margin-bottom: 20px;
    }

    .subtitle {
        font-size: 1.1rem;
        color: #333;
        text-align: center;
        margin-bottom: 40px;
    }

    .stTextArea > div > textarea {
        background-color: #f9f9f9;
        border-radius: 12px;
        padding: 15px;
        font-size: 16px;
        border: 1px solid #ccc;
        box-shadow: inset 0 1px 4px rgba(0,0,0,0.05);
        transition: all 0.3s ease;
    }

    .stButton > button {
        background: linear-gradient(to right, #00b4d8, #0077b6);
        color: white;
        font-size: 16px;
        font-weight: bold;
        padding: 0.75rem 2rem;
        border-radius: 30px;
        border: none;
        transition: all 0.4s ease-in-out;
        box-shadow: 0 4px 15px rgba(0, 183, 255, 0.3);
        margin-top: 1.2rem;
    }

    .stButton > button:hover {
        background: linear-gradient(to right, #0077b6, #00b4d8);
        transform: scale(1.05);
        box-shadow: 0 8px 20px rgba(0, 183, 255, 0.5);
    }

    .prediction {
        margin-top: 2rem;
        text-align: center;
        font-size: 1.3rem;
        font-weight: 600;
        color: #1b1f3b;
        background: #e0f7fa;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# App layout
st.markdown('<div class="main">', unsafe_allow_html=True)
st.markdown("<h1>💬 Twitter Sentiment Analyzer</h1>", unsafe_allow_html=True)
st.write("Enter a tweet to predict whether it's **Positive** or **Negative**:")

user_input = st.text_area("Your Tweet")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        result = predict_sentiment(user_input)
        st.success(f"Prediction: **{result}**")
    else:
        st.warning("⚠️ Please enter a tweet.")

st.markdown("</div>", unsafe_allow_html=True)

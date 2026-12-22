import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st
import os

word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Find the directory containing this Python script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Find the pickle folder inside the script directory
PICKLE_DIR = os.path.join(BASE_DIR, "pickle")

# Load trained model
trained_model = tf.keras.models.load_model(
    os.path.join(PICKLE_DIR, "simple_rnn_model.h5")
)

def decoded_review(encoded_review):
    return " ".join([reverse_word_index.get(i - 3, "?") for i in encoded_review])

def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)
    prediction = trained_model.predict(preprocessed_input)
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    return sentiment, prediction[0][0]

st.title("IMDB Movie Review Sentiment Analysis")

st.write("Enter a movie review to classify it as positive or negative: ")

user_input = st.text_area("Movie Review")

if st.button("Classify"):
    preprocessed_input = preprocess_text(user_input)
    prediction = trained_model.predict(preprocessed_input)
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    st.write(f"Sentiment: {sentiment}")
    st.write(f"Probablity: {prediction[0][0]}")
else:
    st.write("Please enter a movie review")
    
# Open application at http://localhost:8501 

# For deployment in streamlit cloud it's folder structure should be like this:

# NLP_Using_Python/
# │
# └── Machine_Learning_For_NLP/
#     │
#     └── 3.Text_Preprocessing_part2/
#         │
#         ├── Customer_Churn_ANN_Streamlit_App_N8.py
#         ├── requirements.txt
#         │
#         └── pickle/
#             ├── model.h5
#             ├── label_encoder_gender.pkl
#             ├── one_hot_encoder_geo.pkl
#             └── scaler.pkl

# Live app link : https://customer-churn-prediction-aman.streamlit.app
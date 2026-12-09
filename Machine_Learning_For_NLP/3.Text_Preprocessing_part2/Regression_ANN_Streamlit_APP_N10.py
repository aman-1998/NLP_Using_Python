import os
import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# Find the directory containing this Python script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Find the pickle folder inside the script directory
PICKLE_DIR = os.path.join(BASE_DIR, "pickle")

# Load trained model
trained_model = tf.keras.models.load_model(
    os.path.join(PICKLE_DIR, "regression_model.h5")
)

# Load encoders and scaler
with open(os.path.join(PICKLE_DIR, "label_encoder_gender2.pkl"), "rb") as file:
    label_encoder_gender = pickle.load(file)

with open(os.path.join(PICKLE_DIR, "onehot_encoder_geo2.pkl"), "rb") as file:
    onehot_encoder_geo = pickle.load(file)

with open(os.path.join(PICKLE_DIR, "scaler2.pkl"), "rb") as file:
    scaler = pickle.load(file)


st.title("Estimated Salary Prediction")

geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", 18, 92)
balance = st.number_input("Balance")
credit_score = st.number_input("Credit Score")
exited = st.selectbox("Exited", [0,1])
tenure = st.slider("Tenure", 0, 10)
num_of_products = st.slider("Number Of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Gender": [label_encoder_gender.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [has_cr_card],
    "IsActiveMember": [is_active_member],
    "Exited": [exited]
})

geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
)

input_data = pd.concat(
    [input_data.reset_index(drop=True), geo_encoded_df],
    axis=1
)

input_data_scaled = scaler.transform(input_data)

prediction = trained_model.predict(input_data_scaled)

predicted_estimated_salary = prediction[0][0]

st.write(f"Predicted Estimated Salary: {predicted_estimated_salary:.2f}")

# Open application at http://localhost:8501 

# For deployment in streamlit cloud it's folder structure should be like this:

# NLP_Using_Python/
# │
# └── Machine_Learning_For_NLP/
#     │
#     └── 3.Text_Preprocessing_part2/
#         │
#         ├── Regression_ANN_Streamlit_APP_N10.py
#         ├── requirements.txt
#         │
#         └── pickle/
#             ├── regression_model.h5
#             ├── label_encoder_gender2.pkl
#             ├── onehot_encoder_geo2.pkl
#             └── scaler2.pkl
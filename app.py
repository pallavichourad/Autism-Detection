import streamlit as st
import numpy as np
import pickle

# Load your trained model
model = pickle.load(open("best_model.pkl", "rb"))

# Load encoders
gender_enc = pickle.load(open("encoders/gender_encoder.pkl", "rb"))
ethnicity_enc = pickle.load(open("encoders/ethnicity_encoder.pkl", "rb"))
jaundice_enc = pickle.load(open("encoders/jaundice_encoder.pkl", "rb"))
austim_enc = pickle.load(open("encoders/austim_encoder.pkl", "rb"))
country_enc = pickle.load(open("encoders/contry_of_res_encoder.pkl", "rb"))
used_app_enc = pickle.load(open("encoders/used_app_before_encoder.pkl", "rb"))
relation_enc = pickle.load(open("encoders/relation_encoder.pkl", "rb"))

st.set_page_config(page_title="Autism Prediction App", layout="centered")

st.title("🧠 Autism Spectrum Disorder Prediction")
st.markdown("Fill in the details below to predict the risk.")

# --- Input Fields ---

a_scores = []
for i in range(1, 11):
    score = st.selectbox(f"A{i} Score", [0, 1], key=f"a{i}")
    a_scores.append(score)

age = st.number_input("Age", min_value=1, max_value=100, step=1)

gender = st.selectbox("Gender", gender_enc.classes_)
ethnicity = st.selectbox("Ethnicity", ethnicity_enc.classes_)
jaundice = st.selectbox("Jaundice (Yellowing of the skin)", jaundice_enc.classes_)
austim = st.selectbox("Family member with ASD?", austim_enc.classes_)
country = st.selectbox("Country of Residence", country_enc.classes_)
used_app = st.selectbox("Used Screening App Before?", used_app_enc.classes_)
result = st.number_input("Screening Test Score (Integer)", step=1)
relation = st.selectbox("Who is filling this form?", relation_enc.classes_)

if st.button("Predict"):
    # Encode categorical values
    gender_encoded = gender_enc.transform([gender])[0]
    ethnicity_encoded = ethnicity_enc.transform([ethnicity])[0]
    jaundice_encoded = jaundice_enc.transform([jaundice])[0]
    austim_encoded = austim_enc.transform([austim])[0]
    country_encoded = country_enc.transform([country])[0]
    used_app_encoded = used_app_enc.transform([used_app])[0]
    relation_encoded = relation_enc.transform([relation])[0]

    # Combine all inputs
    final_input = np.array([
        *a_scores,
        age,
        gender_encoded,
        ethnicity_encoded,
        jaundice_encoded,
        austim_encoded,
        country_encoded,
        used_app_encoded,
        result,
        relation_encoded
    ]).reshape(1, -1)

    prediction = model.predict(final_input)[0]
    st.success(f"Prediction: {'Autistic Traits Detected' if prediction == 1 else 'No Autistic Traits Detected'}")

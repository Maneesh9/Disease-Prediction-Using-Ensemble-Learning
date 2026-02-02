import streamlit as st
import pickle
import numpy as np
from streamlit_option_menu import option_menu
from streamlit_lottie import st_lottie
import requests

# -------- Load Lottie Animation Safely -------- #
def load_lottie_url(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

# -------- Load Animations -------- #
lottie_heartbeat = load_lottie_url("https://lottie.host/4cc1a942-97a0-4e08-8c04-21a8ea13058d/L2r8nhEpLr.json")
lottie_diabetes = load_lottie_url("https://lottie.host/90b1d436-b39d-4ab4-a91f-fdb7c1c03895/Hs3hxSpqGI.json")

# -------- Load Models -------- #
diabetes_model = pickle.load(open('C:/Users/amerp/OneDrive/Desktop/major project/Ensemble_Voting_Model/voting_model.pkl','rb'))
diabetes_scaler = pickle.load(open('C:/Users/amerp/OneDrive/Desktop/major project/Ensemble_Voting_Model/scaler.pkl','rb'))
heart_model = pickle.load(open('C:/Users/amerp/OneDrive/Desktop/major project/heartdisease/heart_voting_model.pkl', 'rb'))
heart_scaler = pickle.load(open('C:/Users/amerp/OneDrive/Desktop/major project/heartdisease/heart_scaler.pkl','rb'))

# -------- Page Config -------- #
st.set_page_config(page_title="Disease Prediction System", layout="wide")

# -------- Sidebar Menu -------- #
with st.sidebar:
    selected = option_menu("🧬 Disease Prediction System using Ensemble Learning", 
                           ['🏥 Diabetes Prediction', '❤️ Heart Disease Prediction'],
                           icons=['activity', 'heart-pulse'],
                           menu_icon="hospital", default_index=0)

# ===================== DIABETES PREDICTION =====================
if selected == '🏥 Diabetes Prediction':
    col_l, col_r = st.columns([1, 2])
    with col_l:
        if lottie_diabetes:
            st_lottie(lottie_diabetes, height=300)
        else:
            st.warning("⚠️ Could not load diabetes animation.")
    with col_r:
        st.title("Diabetes Prediction using Ensemble Learning")
        st.markdown("#### Please input the following patient details:")

    with st.form("diabetes_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            Pregnancies = st.text_input("Number of Pregnancies")
            SkinThickness = st.text_input("Skin Thickness")
            DiabetesPedigreeFunction = st.text_input("Diabetes Pedigree Function")
        with col2:
            Glucose = st.text_input("Glucose Level")
            Insulin = st.text_input("Insulin Level")
            Age = st.text_input("Age")
        with col3:
            BloodPressure = st.text_input("Blood Pressure")
            BMI = st.text_input("BMI")

        submitted = st.form_submit_button("Predict Diabetes")

    if submitted:
        try:
            input_data = np.array([[float(Pregnancies), float(Glucose), float(BloodPressure), float(SkinThickness),
                                    float(Insulin), float(BMI), float(DiabetesPedigreeFunction), float(Age)]])
            scaled_input = diabetes_scaler.transform(input_data)
            prediction = diabetes_model.predict(scaled_input)

            if prediction[0] == 1:
                st.error("🚨 The person is **Diabetic**", icon="⚠️")
            else:
                st.success("✅ The person is **Not Diabetic**", icon="🟢")
        except ValueError:
            st.warning("⚠️ Please enter valid numeric values for all fields.")

# ===================== HEART DISEASE PREDICTION =====================
if selected == '❤️ Heart Disease Prediction':
    col_l, col_r = st.columns([1, 2])
    with col_l:
        if lottie_heartbeat:
            st_lottie(lottie_heartbeat, height=300)
        else:
            st.warning("⚠️ Could not load heart animation.")
    with col_r:
        st.title("Heart Disease Prediction using Ensemble Learning")
        st.markdown("#### Enter patient cardiovascular data:")

    with st.form("heart_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.text_input("Age (years)")
            trestbps = st.text_input("TRESTBPS")
            restecg = st.selectbox("RESTECG", [0, 1, 2])
            oldpeak = st.text_input("OLDPEAK")
            thal = st.selectbox("Thal", [1, 2, 3])

        with col2:
            sex = st.selectbox("Sex ", [0, 1])
            chol = st.text_input("CHOL")
            thalach = st.text_input("THALACH")
            slope = st.selectbox("Slope", [0, 1, 2])

        with col3:
            cp = st.selectbox("CP  Chest Pain Type ", [0, 1, 2, 3])
            fbs = st.selectbox("FBS", [0, 1])
            exang = st.selectbox("EXANG", [0, 1])
            ca = st.selectbox("CA", [0, 1, 2, 3])


        heart_submit = st.form_submit_button("Predict Heart Disease")

    if heart_submit:
        try:
            heart_data = np.array([[float(age), float(sex), float(cp), float(trestbps), float(chol), float(fbs),
                                     float(restecg), float(thalach), float(exang), float(oldpeak),
                                     float(slope), float(ca), float(thal)]])
            scaled_input = heart_scaler.transform(heart_data)
            prediction = heart_model.predict(scaled_input)

            if prediction[0] == 1:
                st.error("💔 The person **has Heart Disease**", icon="⚠️")
            else:
                st.success("💖 The person **does not have Heart Disease**", icon="✅")
        except ValueError:
            st.warning("⚠️ Please enter valid numeric values for all fields.")

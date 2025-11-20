import streamlit as st #UI web
import numpy as np #for arrays and calcul
import pandas as pd #dataset manipulation
import joblib #load the model 

# Load trained model and scaler
classifier = joblib.load("svm_diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load dataset for median values
diabetes_dataset = pd.read_csv("diabetes.csv")
feature_columns = diabetes_dataset.drop(columns="Outcome", axis=1).columns
median_values = diabetes_dataset.median()

# Streamlit UI
st.title("Diabetes Prediction")

st.write("Enter patient data below:")

# Input fields for each feature
input_data = {}
for col in feature_columns:
    value = st.number_input(f"{col}", value=float(median_values[col]))
    input_data[col] = value

# Predict button
if st.button("Predict"):
    # Convert input to array
    input_array = np.array([list(input_data.values())])
    # Scale
    input_scaled = scaler.transform(input_array)
    # Prediction
    prediction = classifier.predict(input_scaled)
    # Display result
    if prediction[0] == 0:
        st.success("Prediction: Non-diabetic")
    else:
        st.error("Prediction: Diabetic")

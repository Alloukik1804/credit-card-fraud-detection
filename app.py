import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load model
model = joblib.load("fraud_model.pkl")

# Load dataset
df = pd.read_csv("creditcard.csv")

st.title("💳 Credit Card Fraud Detection")

st.write("Choose an option below:")

# Option 1: Manual Entry
st.subheader("Manual Transaction Entry")

time = st.number_input("Time")
amount = st.number_input("Amount")

# We will auto-fill other 28 values as 0 for simplicity
if st.button("Predict Manual Entry"):
    input_data = np.zeros((1, 30))
    input_data[0, 0] = time        # Time
    input_data[0, -1] = amount     # Amount

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("🚨 Fraudulent Transaction")
    else:
        st.success("✅ Legitimate Transaction")


# -------------------------------------
# Option 2: Random Transaction
# -------------------------------------

st.subheader("Test Random Transaction From Dataset")

if st.button("Test Random Transaction"):
    random_row = df.sample(1)

    st.write("Random Transaction Details:")
    st.write(random_row)

    X_random = random_row.drop("Class", axis=1)

    prediction = model.predict(X_random)

    if prediction[0] == 1:
        st.error("🚨 Model Prediction: Fraudulent Transaction")
    else:
        st.success("✅ Model Prediction: Legitimate Transaction")

    st.write("Actual Class:", "Fraud" if random_row["Class"].values[0] == 1 else "Legit")

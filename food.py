#importing important libraries.
import streamlit as st
import pandas as pd
import joblib

# Load the trained model, scaler, and columns list
model = joblib.load('./models/Logistic_food.pkl')
scaler = joblib.load('./models/scaler.pkl')
columns = joblib.load('./models/columns.pkl')

#set the page title for browser and layout as wide.
st.set_page_config(
    page_title="Food Ordering Predictor", 
    layout="wide")

st.title("Food Order Prediction System")

#taking numerical input fields
age = st.number_input(
    "Age",
    min_value = 10,
    max_value = 80,
    value = 25
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value = 1000,
    max_value = 100000,
    value = 5000
)

family_size = st.number_input(
    "Family Size",
    min_value = 1,
    max_value = 10, 
    value = 3
)

#taking text pincode as input.
pincode = st.text_input(
    "Pincode",
    value = "441001"
)

#selecting one of the option.
gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

maritual_status = st.selectbox(
    "Marital Status",   
    ["Single", "Married"]
)

occupation = st.selectbox(
    "Occupation",
    ["Student", "Employee" , "Self Employeed" , "House wife"]
)   

education = st.selectbox(
    "Education Level",
    ["Graduate", "Postgraduate", "Ph.D", "School" , "uneducated"]
)   


if st.button("Predict"):                            #predict button.
    input_data = pd.DataFrame({                      #dataframe for user input.
       ' age' : [age],
        'monthly_income' : [monthly_income],
        'family_size' : [family_size],
        'pincode' : [pincode],
        'gender' : [gender],
        'maritual_status' : [maritual_status],
        'occupation' : [occupation],
        'education' : [education]
    })

 # Convert categorical columns into dummy variables.
    input_data = pd.get_dummies(input_data, drop_first=True)

    # Match the training columns.
    input_data = input_data.reindex(columns=columns, fill_value=0)

    # Scale the input data.
    input_data = scaler.transform(input_data)

    # Make prediction.
    prediction = model.predict(input_data)

    # Display the prediction.
    if prediction[0] == "Yes":
        st.success("🍔 Prediction: The customer is likely to order food online.")
    else:
        st.error("❌ Prediction: The customer is not likely to order food online.")
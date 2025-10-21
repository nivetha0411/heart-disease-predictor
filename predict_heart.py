import pandas as pd
import pickle

# ------------------ Load trained model and columns ------------------
with open("random_forest_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("model_columns.pkl", "rb") as file:
    model_columns = pickle.load(file)

# ------------------ Get user input ------------------
print("Enter the following details:")

Age = int(input("Age: "))
Sex = input("Sex (M/F): ")
ChestPainType = input("ChestPainType (TA/ATA/NAP/ASY): ")
RestingBP = int(input("RestingBP: "))
Cholesterol = int(input("Cholesterol: "))
FastingBS = int(input("FastingBS (0/1): "))
RestingECG = input("RestingECG (Normal/ST/TWaveAbnormality): ")
MaxHR = int(input("MaxHR: "))
ExerciseAngina = input("ExerciseAngina (Y/N): ")
Oldpeak = float(input("Oldpeak: "))
ST_Slope = input("ST_Slope (Up/Flat/Down): ")

# ------------------ Create DataFrame ------------------
input_data = pd.DataFrame({
    "Age": [Age],
    "RestingBP": [RestingBP],
    "Cholesterol": [Cholesterol],
    "FastingBS": [FastingBS],
    "MaxHR": [MaxHR],
    "Oldpeak": [Oldpeak],
    "Sex": [Sex],
    "ChestPainType": [ChestPainType],
    "RestingECG": [RestingECG],
    "ExerciseAngina": [ExerciseAngina],
    "ST_Slope": [ST_Slope]
})

# ------------------ Preprocess categorical columns ------------------
input_data = pd.get_dummies(input_data)

# Add missing columns with 0
for col in model_columns:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder columns to match training
input_data = input_data[model_columns]

# ------------------ Make prediction ------------------
prediction = model.predict(input_data)

result = "Yes" if prediction[0] == 1 else "No"
print("\nPrediction: Does the person have Heart Disease? ->", result)

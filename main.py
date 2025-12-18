import joblib
import pandas as pd
import numpy as np

# Load model and scaler
model = joblib.load("models/linear_regression_model.pkl")
scaler = joblib.load("models/scaler.pkl")

print("\n🎓 Student Performance Predictor\n")

def get_float_input(prompt, min_val, max_val):
    while True:
        try:
            value = float(input(prompt))
            if min_val <= value <= max_val:
                return value
            print(f"Value must be between {min_val} and {max_val}")
        except ValueError:
            print("Please enter a valid number.")

def get_binary_input(prompt):
    while True:
        try:
            value = int(input(prompt))
            if value in (0, 1):
                return value
            print("Enter 1 for Yes or 0 for No.")
        except ValueError:
            print("Please enter 0 or 1.")

# Collect inputs
hours_studied = get_float_input("Enter hours studied per day (0 - 12): ", 0, 12)
attendance = get_float_input("Enter attendance percentage (0 - 100): ", 0, 100)
previous_score = get_float_input("Enter previous exam score (0 - 100): ", 0, 100)
sleep_hours = get_float_input("Enter average sleep hours per day (0 - 12): ", 0, 12)
extracurricular = get_binary_input("Participates in extracurricular activities? (1 = Yes, 0 = No): ")

# ✅ CREATE DATAFRAME WITH FEATURE NAMES
input_df = pd.DataFrame([{
    "hours_studied": hours_studied,
    "attendance": attendance,
    "previous_score": previous_score,
    "sleep_hours": sleep_hours,
    "extracurricular": extracurricular
}])

# Scale and predict
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)

# Clamp prediction to valid score range
final_score = max(0, min(100, prediction[0]))

print(f"\n📊 Predicted Final Score: {final_score:.2f}")
print("✅ Prediction complete!")

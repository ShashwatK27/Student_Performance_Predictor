import joblib
import numpy as np

model = joblib.load("../models/linear_regression_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

sample = np.array([[5, 85, 78, 7, 1]])  # hours, attendance, prev_score, sleep, extra
sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)
print("Predicted Final Score:", prediction[0])

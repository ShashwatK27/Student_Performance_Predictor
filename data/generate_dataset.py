import pandas as pd
import numpy as np

np.random.seed(42)

NUM_SAMPLES = 6000

hours_studied = np.random.randint(0, 10, NUM_SAMPLES)
attendance = np.random.randint(50, 100, NUM_SAMPLES)
previous_score = np.random.randint(35, 100, NUM_SAMPLES)
sleep_hours = np.random.randint(4, 9, NUM_SAMPLES)
extracurricular = np.random.randint(0, 2, NUM_SAMPLES)

# Core logic for final score
final_score = (
    0.35 * previous_score +
    0.25 * attendance +
    4.0 * hours_studied +
    2.0 * sleep_hours +
    3.0 * extracurricular +
    np.random.normal(0, 5, NUM_SAMPLES)   # noise
)

# Clamp scores between 0 and 100
final_score = np.clip(final_score, 0, 100).astype(int)

df = pd.DataFrame({
    "hours_studied": hours_studied,
    "attendance": attendance,
    "previous_score": previous_score,
    "sleep_hours": sleep_hours,
    "extracurricular": extracurricular,
    "final_score": final_score
})

df.to_csv("student_data.csv", index=False)

print("✅ Dataset generated successfully!")
print(df.head())

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv("../data/student_data.csv")

X = df.drop("final_score", axis=1)
y = df["final_score"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train final model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Save model & scaler
joblib.dump(model, "../models/linear_regression_model.pkl")
joblib.dump(scaler, "../models/scaler.pkl")

print("✅ Model and scaler saved successfully")

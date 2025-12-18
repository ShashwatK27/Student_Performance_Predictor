import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("../data/student_data.csv")

X = df.drop("final_score", axis=1)
y = df["final_score"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# FEATURE SCALING

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# LINEAR REGRESSION

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)
lr_r2 = r2_score(y_test, lr_preds)
print(f"Linear Regression R2 Score: {lr_r2:.4f}")

# POLYNOMIAL REGRESSION

poly = PolynomialFeatures(degree=2, include_bias=False)

X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)
poly_preds = poly_model.predict(X_test_poly)
poly_r2 = r2_score(y_test, poly_preds)
print(f"Polynomial Regression R2 Score: {poly_r2:.4f}")

# SUPPORT VECTOR REGRESSION

svr_model = SVR(kernel="rbf", C=100, gamma="scale")
svr_model.fit(X_train_scaled, y_train)
svr_preds = svr_model.predict(X_test_scaled)
svr_r2 = r2_score(y_test, svr_preds)
print(f"Support Vector Regression R2 Score: {svr_r2:.4f}")

# DECISION TREE REGRESSION

dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, y_train)
dt_preds = dt_model.predict(X_test)
dt_r2 = r2_score(y_test, dt_preds)
print(f"Decision Tree Regression R2 Score: {dt_r2:.4f}")

# RANDOM FOREST REGRESSION

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_preds)
print(f"Random Forest Regression R2 Score: {rf_r2:.4f}")

#Model Analysis

results = {
    "Model": [
        "Linear Regression",
        "Polynomial Regression (deg=2)",
        "Support Vector Regression",
        "Decision Tree Regression",
        "Random Forest Regression"
    ],
    "R2 Score": [
        lr_r2,
        poly_r2,
        svr_r2,
        dt_r2,
        rf_r2
    ]
}

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="R2 Score", ascending=False)
print("\nModel Comparison:")
print(results_df.to_string(index=False))



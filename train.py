import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

import joblib

# Load dataset
df = pd.read_csv("/workspaces/Students-Score-Dataset---Linear-Regression/Student-Score-Predictor/Data/student_scores.csv")
X = df[["Hours"]]
y = df["Scores"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

mse = mean_squared_error(y_test, prediction)

print("Mean Squared Error:", mse)

# Save model
joblib.dump(model, "model/model.pkl")

print("Model Saved")

pred = model.predict(X_test)

comparison = pd.DataFrame({

    "Actual": y_test,

    "Predicted": pred

})

print(comparison)

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("MAE :", mean_absolute_error(y_test, prediction))

print("MSE :", mean_squared_error(y_test, prediction))

print("R2 :", r2_score(y_test, prediction))
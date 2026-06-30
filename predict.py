import joblib

model = joblib.load("model/model.pkl")

hours = float(input("Enter study hours: "))

prediction = model.predict([[hours]])

print(f"Predicted Score: {prediction[0]:.2f}")
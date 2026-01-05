# Week 13: Model Deployment - Credit Card Fraud Detection

# Step 1: Install Flask (for Colab deployment)
!pip install flask-ngrok

# Step 2: Save trained model
import joblib

# Replace 'rf' with your trained Random Forest or Logistic Regression model
# Example:
# rf = trained_model_here
joblib.dump(rf, "fraud_model.pkl")
print("Model saved successfully!")

# Step 3: Create Flask app
from flask import Flask, request, jsonify
from flask_ngrok import run_with_ngrok
import pandas as pd

# Load saved model
model = joblib.load("fraud_model.pkl")

# Initialize Flask app
app = Flask(__name__)
run_with_ngrok(app)  # Run on ngrok in Colab

@app.route("/")
def home():
    return "Credit Card Fraud Detection API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()  # expects JSON input
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return jsonify({"fraud_prediction": int(prediction[0])})

if __name__ == "__main__":
    app.run()

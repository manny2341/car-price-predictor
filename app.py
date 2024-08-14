"""
Project 2: Car Price Predictor - Flask Web App
Run with: python3 app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, request, render_template
from joblib import load
import pandas as pd

app = Flask(__name__)

# Load the trained pipeline model once when the app starts
model = load("model.joblib")


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect form inputs — must match training column names exactly
        make = request.form["make"]
        colour = request.form["colour"]
        doors = float(request.form["doors"])
        odometer = float(request.form["odometer"])

        # Build a DataFrame (same format as training data)
        input_data = pd.DataFrame([{
            "Make": make,
            "Colour": colour,
            "Doors": doors,
            "Odometer (KM)": odometer,
        }])

        # Predict price
        predicted_price = model.predict(input_data)[0]

        result = {
            "price": f"${predicted_price:,.0f}",
            "make": make,
            "colour": colour,
            "doors": int(doors),
            "odometer": f"{odometer:,.0f} KM",
        }

    except Exception as e:
        result = {"error": str(e)}

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)

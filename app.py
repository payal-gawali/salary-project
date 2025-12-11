from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load models
linear_model = joblib.load("model/linear_model.joblib")
logistic_model = joblib.load("model/logistic_model.joblib")
metadata = joblib.load("model/metadata.joblib")  # contains median threshold


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    name = request.form.get("name")
    experience = float(request.form.get("experience"))

    # Linear regression prediction
    predicted_salary = linear_model.predict(np.array([[experience]]))[0]
    predicted_salary = round(predicted_salary, 2)

    # Logistic regression (High or Low salary)
    classification = logistic_model.predict(np.array([[experience]]))[0]
    salary_type = "HIGH Salary" if classification == 1 else "LOW Salary"

    return render_template(
        "index.html",
        name=name,
        experience=experience,
        predicted_salary=predicted_salary,
        salary_type=salary_type,
        threshold=metadata["median_salary"],
    )


# ---------------- API for Postman ----------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    experience = float(data["experience"])
    name = data.get("name", "Unknown")

    predicted_salary = linear_model.predict(np.array([[experience]]))[0]
    predicted_salary = round(predicted_salary, 2)

    classification = logistic_model.predict(np.array([[experience]]))[0]
    salary_type = "HIGH Salary" if classification == 1 else "LOW Salary"

    return jsonify({
        "name": name,
        "predicted_salary": predicted_salary,
        "salary_type": salary_type,
        "threshold": metadata["median_salary"]
    })


if __name__ == "__main__":
    app.run(debug=True)

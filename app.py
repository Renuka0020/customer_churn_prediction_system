from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

data = pd.read_csv("telecom_churn.csv")

le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

X = data.drop("Churn", axis=1)
y = data["Churn"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

history = []

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    probability = ""

    if request.method == "POST":
        features = [
            int(request.form["gender"]),
            int(request.form["senior"]),
            int(request.form["partner"]),
            int(request.form["dependents"]),
            int(request.form["tenure"]),
            float(request.form["monthly"]),
            float(request.form["total"])
        ]

        final = np.array([features])
        result = model.predict(final)[0]
        prob = model.predict_proba(final)[0][1] * 100

        if result == 1:
            prediction = "Customer is likely to CHURN ❌"
        else:
            prediction = "Customer is likely to STAY ✅"

        probability = f"Churn Probability: {prob:.2f}%"

        history.append([
            "Male" if features[0]==1 else "Female",
            "Yes" if features[1]==1 else "No",
            "Yes" if features[2]==1 else "No",
            "Yes" if features[3]==1 else "No",
            features[4], features[5], features[6],
            "CHURN" if result==1 else "STAY",
            f"{prob:.2f}%"
        ])

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        history=history
    )

if __name__ == "__main__":
    app.run(debug=True)

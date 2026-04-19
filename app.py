from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return "Sales Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = list(data.values())
    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)[0]

    return jsonify({
        "Predicted Sales": float(prediction)
    })

if __name__ == "__main__":
    app.run(debug=True)
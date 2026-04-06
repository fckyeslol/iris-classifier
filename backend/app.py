from flask import Flask, request, jsonify
import joblib
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = joblib.load("model.pkl")

@app.route("/predict", methods =["POST"])
def predict():
    data = request.json
    
    sepal_length = float(data["sepal_length"])
    sepal_width = float(data["sepal_width"])
    petal_length = float(data["petal_length"])
    petal_width = float(data["petal_width"])

    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    probabilities = model.predict_proba(X)[0].tolist()
    predicted_class = int(np.argmax(probabilities))

    class_names = ["Setosa", "Versicolor", "Virginica"]

    return jsonify({
        "predicted_class": class_names[predicted_class],
        "probabilities": {
            "setosa": probabilities[0],
            "Versicolor": probabilities[1],
            "Virginica": probabilities[2]
        }
    })

if __name__ == "__main__":
    app.run(debug = True)
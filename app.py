from flask import Flask , request,jsonify
import joblib

app = Flask(__name__)

# Load the train model
model = joblib.load("model/model.pkl")

@app.route("/")
def home():
    return jsonify(
        {"message":"student Performance Prediction API",
        "status": "Running"
    })

@app.route("/predict",methods = ["POST"])
def predict():
    data = request.get_json()
    study_hours = data["study_hours"]
    attendance = data["attendance"]
    previous_score = data["previous_score"]

    prediction = model.predict([
        [
            study_hours,
            attendance,
            previous_score
        ]
    ])
    if prediction[0]==1:
        result = "Pass"
    else:
        result = "Fail"

    return jsonify({
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "prediction": result
    })

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000
    )
    
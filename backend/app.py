from flask import Flask, request, jsonify
import pickle
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

with open("../placement_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../label_encoder.pkl", "rb") as f:
    le = pickle.load(f)


@app.route("/")
def home():
    return "Student Placement Prediction API is running 🚀"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        input_df = pd.DataFrame([{
            "CGPA": data["cgpa"],
            "Internships": data["internships"],
            "Projects": data["projects"],
            "Workshops/Certifications": data["workshops"],
            "AptitudeTestScore": data["aptitude"],
            "SoftSkillsRating": data["softskills"],
            "ExtracurricularActivities": data["extra"],  
            "PlacementTraining": data["training"],        
            "SSC_Marks": data["ssc"],
            "HSC_Marks": data["hsc"]
        }])

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        label = le.inverse_transform([pred])[0]

        return jsonify({
            "prediction": label,
            "probability": round(float(prob), 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)
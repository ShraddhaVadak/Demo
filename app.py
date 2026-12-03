from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model and columns
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get inputs
        input_data = {
            "Attendance_Percentage": float(request.form["attendance"]),
            "Internal_Marks": float(request.form["internal"]),
            "Assignment_Score": float(request.form["assignment"]),
            "Study_Hours_Per_Week": float(request.form["study"]),
            "Hackathon_Participation_Count": float(request.form["hackathon"]),
            "GPA": float(request.form["gpa"]),
            "Sports_Participation": request.form["sports"],
            "Club_Activity": request.form["club"]
        }

        # Convert to DataFrame
        df = pd.DataFrame([input_data])

        # Encoding
        df = pd.get_dummies(df)

        # Match training columns
        df = df.reindex(columns=columns, fill_value=0)

        # Predict
        prediction = model.predict(df)[0]

        # Result
        result = "Good Performance " if prediction == 1 else "At Risk "

        return render_template("result.html", result=result)

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
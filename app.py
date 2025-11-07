from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/student_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")
grade_encoder = joblib.load("models/grade_encoder.pkl")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            form_data = {
                'gender': request.form['gender'],
                'race_ethnicity': request.form['race_ethnicity'],
                'parental_level_of_education': request.form['parental_level_of_education'],
                'lunch': request.form['lunch'],
                'test_preparation_course': request.form['test_preparation_course'],
                'math_score': float(request.form['math_score']),
                'reading_score': float(request.form['reading_score']),
                'writing_score': float(request.form['writing_score']),
                'science_score': float(request.form['science_score']),
            }
            form_data['total_score'] = form_data['math_score'] + form_data['reading_score'] + form_data['writing_score'] + form_data['science_score']

            for col, le in label_encoders.items():
                form_data[col] = le.transform([form_data[col]])[0]

            input_df = pd.DataFrame([form_data])
            pred = model.predict(input_df)[0]
            prediction = grade_encoder.inverse_transform([pred])[0]

        except Exception as e:
            prediction = f"Error: {e}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)

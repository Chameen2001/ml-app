from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

application = Flask(__name__)

# Load saved artifacts
model = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')
le_dict = joblib.load('le_dict.joblib')

# Define categorical options (based on dataset attributes)
job_options = ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown']
marital_options = ['divorced', 'married', 'single', 'unknown']
education_options = ['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 'illiterate', 'professional.course', 'university.degree', 'unknown']
default_options = ['no', 'yes', 'unknown']
housing_options = ['no', 'yes', 'unknown']
loan_options = ['no', 'yes', 'unknown']
contact_options = ['cellular', 'telephone', 'unknown']
month_options = ['mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
day_of_week_options = ['mon', 'tue', 'wed', 'thu', 'fri']
poutcome_options = ['failure', 'nonexistent', 'success', 'unknown']

# Numeric columns (for scaling)
numeric_cols = ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']

@application.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Collect form data
        inputs = {
            'age': float(request.form['age']),
            'job': request.form['job'],
            'marital': request.form['marital'],
            'education': request.form['education'],
            'default': request.form['default'],
            'housing': request.form['housing'],
            'loan': request.form['loan'],
            'contact': request.form['contact'],
            'month': request.form['month'],
            'day_of_week': request.form['day_of_week'],
            'campaign': float(request.form['campaign']),
            'pdays': float(request.form['pdays']),
            'previous': float(request.form['previous']),
            'poutcome': request.form['poutcome'],
            'emp.var.rate': float(request.form['emp.var.rate']),
            'cons.price.idx': float(request.form['cons.price.idx']),
            'cons.conf.idx': float(request.form['cons.conf.idx']),
            'euribor3m': float(request.form['euribor3m']),
            'nr.employed': float(request.form['nr.employed'])
        }

        # Create DataFrame
        df = pd.DataFrame([inputs])

        # Encode categoricals using saved encoders
        categorical_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'day_of_week', 'poutcome']
        for col in categorical_cols:
            # Handle if user selects 'unknown' (replace with mode as in training, but for simplicity, assume encoder handles it)
            if inputs[col] == 'unknown':
                # You could replace with mode here if needed, but since encoder was fit after replacement, transform directly
                pass
            df[col] = le_dict[col].transform(df[col])

        # Scale numerics
        df[numeric_cols] = scaler.transform(df[numeric_cols])

        # Predict
        prediction = model.predict(df)[0]
        result = 'Yes' if prediction == 1 else 'No'  # Assuming 0='no', 1='yes'

        return render_template('index.html', prediction=result, **globals())  # Pass options back to form

    return render_template('index.html', **globals())  # Pass options to form

if __name__ == '__main__':
    application.run(debug=True)

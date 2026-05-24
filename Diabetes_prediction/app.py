# Flask API for Diabetes Prediction
from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

# Load the trained model (update the filename if needed)
model = pickle.load(open('diabetes_model.pkl', 'rb'))

@app.route('/')
def home():
    return "Diabetes Prediction API is running. Use /predict endpoint."

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    # Example: data = {"input": [6,148,72,35,0,33.6,0.627,50]}
    input_data = np.array(data['input']).reshape(1, -1)
    prediction = model.predict(input_data)
    result = 'Diabetic' if prediction[0] == 1 else 'Not Diabetic'
    return jsonify({'prediction': int(prediction[0]), 'result': result})

if __name__ == '__main__':
    app.run(debug=True)

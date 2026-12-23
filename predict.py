import pickle
import pandas as pd

from flask import Flask, request, jsonify

# Load trained model

model_file = 'models/model.bin'

with open(model_file, 'rb') as f_in:
    model, threshold = pickle.load(f_in)


app = Flask('delivery-delay-prediction')

@app.route('/', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

@app.route('/predict', methods=['POST'])
def predict():
    order = request.get_json()

    X = pd.DataFrame([order])

    y_pred = model.predict_proba(X)[0, 1]

    is_late = y_pred >= threshold

    result = {
        'late_probability': float(y_pred),
        'threshold': float(threshold),
        'late': bool(is_late)
    }

    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=9696)
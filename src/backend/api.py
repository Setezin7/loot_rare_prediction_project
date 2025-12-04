
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os


app = Flask(__name__)


here = os.path.dirname(__file__)
artifacts_path = os.path.normpath(os.path.join(here, '..', 'models', 'artifacts.pkl'))
artifacts = joblib.load(artifacts_path)
model_pipeline = artifacts['model_pipeline']
feature_columns = artifacts['feature_columns']

WEAPON_OPTIONS = ['sword', 'axe', 'bow', 'staff', 'dagger', 'mace']


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict the drop chance percentage for rare loot.

    Expected JSON payload:
    {
        "features": {
            "weapon_type": "sword",
            "attribute1": value,
            ...
        }
    }

    Returns:
        JSON with predicted drop chance and per-model predictions
    """

    data = request.get_json()
    if not data:
        return jsonify({'error': 'JSON body required'}), 400

   
    if isinstance(data, dict) and 'features' in data:
        features_input = data['features']

      
        if isinstance(features_input, dict):
            row = {k: features_input.get(k, 0) for k in feature_columns}
        elif isinstance(features_input, list):
            row = dict(zip(feature_columns, features_input))
        else:
            return jsonify({'error': 'Invalid features format'}), 400
    else:
        return jsonify(
            {'error': 'Use JSON with key "features" (dict or list)'}
        ), 400

   
    if row.get('weapon_type') not in WEAPON_OPTIONS:
        try:
            weapon_idx = int(row.get('weapon_type'))
            row['weapon_type'] = WEAPON_OPTIONS[weapon_idx % len(WEAPON_OPTIONS)]
        except Exception:
            row['weapon_type'] = 'sword'

    
    input_df = pd.DataFrame([row])
    main_prediction = model_pipeline.predict(input_df)[0]

    
    preprocessor = model_pipeline.named_steps['prep']
    X_transformed = preprocessor.transform(input_df)
    estimators = model_pipeline.named_steps['voting'].estimators_

    per_model_predictions = {}
    for model_name, estimator in estimators:
        try:
            prediction = estimator.predict(X_transformed)
            per_model_predictions[model_name] = float(prediction[0])
        except Exception:
            per_model_predictions[model_name] = None

    response = {
        'predicted_drop_chance_pct': float(round(main_prediction, 3)),
        'per_model_predictions': per_model_predictions
    }
    return jsonify(response)


if __name__ == '__main__':
    app.run(debug=True, port=5000)

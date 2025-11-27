
from flask import Flask, request, jsonify
import joblib, pandas as pd

app = Flask(__name__)
art = joblib.load('artifacts.pkl')
model_pipeline = art['model_pipeline']
feature_cols = art['feature_columns']
weapon_options = ['sword','axe','bow','staff','dagger','mace']

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error':'JSON body required'}), 400
    if isinstance(data, dict) and 'features' in data:
        x_in = data['features']
        if isinstance(x_in, dict):
            row = {k: x_in.get(k, 0) for k in feature_cols}
        elif isinstance(x_in, list):
            row = dict(zip(feature_cols, x_in))
        else:
            return jsonify({'error':'Invalid features format'}), 400
    else:
        return jsonify({'error':'Use JSON with key "features" (dict or list)'}), 400

    if row.get('weapon_type') not in weapon_options:
        try:
            idx = int(row.get('weapon_type'))
            row['weapon_type'] = weapon_options[idx % len(weapon_options)]
        except Exception:
            row['weapon_type'] = 'sword'

    df = pd.DataFrame([row])
    pred = model_pipeline.predict(df)[0]
    preprocessor = model_pipeline.named_steps['prep']
    X_trans = preprocessor.transform(df)
    estimators = model_pipeline.named_steps['voting'].estimators_
    per_preds = {}
    for name, est in estimators:
        try:
            p = est.predict(X_trans)
            per_preds[name] = float(p[0])
        except Exception:
            per_preds[name] = None
    response = {
        'predicted_drop_chance_pct': float(round(pred,3)),
        'per_model_predictions': per_preds
    }
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True, port=5000)


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

df = pd.read_csv('dataset_synthetic.csv')
X = df.drop('drop_chance_pct', axis=1)
y = df['drop_chance_pct']

cat_cols = ['weapon_type']
preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
], remainder='passthrough')

rf = RandomForestRegressor(n_estimators=200, random_state=42)
gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)

voting = Pipeline([
    ('prep', preprocessor),
    ('voting', VotingRegressor(estimators=[('rf', rf), ('gbr', gbr)]))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
voting.fit(X_train, y_train)

preds = voting.predict(X_test)
print('MAE:', mean_absolute_error(y_test, preds))
print('MSE:', mean_squared_error(y_test, preds))
print('R2:', r2_score(y_test, preds))

import joblib
joblib.dump({'model_pipeline': voting, 'feature_columns': list(X.columns)}, 'artifacts.pkl')
print('Saved artifacts.pkl')

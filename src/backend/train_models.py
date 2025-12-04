"""
Model Training Script for Loot Rare Prediction

This module trains ensemble models to predict the drop chance percentage
of rare items based on game attributes like weapon type.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


DATASET_PATH = '../models/dataset_synthetic.csv'
OUTPUT_PATH = '../models/artifacts.pkl'
RANDOM_STATE = 42
TEST_SIZE = 0.2


RF_N_ESTIMATORS = 200
GBR_N_ESTIMATORS = 200
GBR_LEARNING_RATE = 0.05


def load_and_prepare_data(dataset_path):
    """
    Load dataset and prepare features and target.

    Args:
        dataset_path (str): Path to the CSV dataset file

    Returns:
        tuple: Features (X) and target (y) DataFrames
    """
    df = pd.read_csv(dataset_path)
    X = df.drop('drop_chance_pct', axis=1)
    y = df['drop_chance_pct']
    return X, y


def create_pipeline():
    """
    Create the ML pipeline with preprocessing and ensemble models.

    Returns:
        Pipeline: Scikit-learn pipeline with preprocessor and voting regressor
    """
    
    categorical_columns = ['weapon_type']

    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_columns)
        ],
        remainder='passthrough'
    )

    
    random_forest = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        random_state=RANDOM_STATE
    )
    gradient_boosting = GradientBoostingRegressor(
        n_estimators=GBR_N_ESTIMATORS,
        learning_rate=GBR_LEARNING_RATE,
        random_state=RANDOM_STATE
    )

   
    pipeline = Pipeline([
        ('prep', preprocessor),
        ('voting', VotingRegressor(
            estimators=[
                ('random_forest', random_forest),
                ('gradient_boosting', gradient_boosting)
            ]
        ))
    ])

    return pipeline


def train_and_evaluate(pipeline, X_train, X_test, y_train, y_test):
    """
    Train the pipeline and evaluate performance metrics.

    Args:
        pipeline: Scikit-learn pipeline
        X_train: Training features
        X_test: Testing features
        y_train: Training target
        y_test: Testing target

    Returns:
        tuple: Predictions and dictionary of metrics
    """
    # Train the model
    pipeline.fit(X_train, y_train)

    # Make predictions
    predictions = pipeline.predict(X_test)

    # Calculate metrics
    metrics = {
        'MAE': mean_absolute_error(y_test, predictions),
        'MSE': mean_squared_error(y_test, predictions),
        'R2': r2_score(y_test, predictions)
    }

    return predictions, metrics


def save_artifacts(pipeline, X, output_path):
    """
    Save the trained model and feature columns to disk.

    Args:
        pipeline: Trained Scikit-learn pipeline
        X: Original features DataFrame
        output_path (str): Path where to save the artifacts
    """
    artifacts = {
        'model_pipeline': pipeline,
        'feature_columns': list(X.columns)
    }
    joblib.dump(artifacts, output_path)
    print(f'Successfully saved artifacts to {output_path}')


def main():
    """Main training pipeline."""
    print('Loading dataset...')
    X, y = load_and_prepare_data(DATASET_PATH)

    print('Creating pipeline...')
    pipeline = create_pipeline()

    print('Splitting data...')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print('Training models...')
    predictions, metrics = train_and_evaluate(
        pipeline,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print('\n=== Model Performance ===')
    for metric_name, metric_value in metrics.items():
        print(f'{metric_name}: {metric_value:.6f}')

    print('\nSaving artifacts...')
    save_artifacts(pipeline, X, OUTPUT_PATH)


if __name__ == '__main__':
    main()

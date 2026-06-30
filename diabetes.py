import os
import mlflow
import mlflow.sklearn

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor

import plotly.express as px

# -------------------------------
# Create folders
# -------------------------------

os.makedirs("plots", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -------------------------------
# MLflow Experiment
# -------------------------------

mlflow.set_experiment("Diabetes_Regression_Project")

# -------------------------------
# Load Dataset
# -------------------------------

diabetes = load_diabetes(as_frame=True)

X = diabetes.data
y = diabetes.target

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Start MLflow Run
# -------------------------------

with mlflow.start_run():

    # Enable Autologging
    mlflow.sklearn.autolog()

    # -------------------------------
    # Model
    # -------------------------------

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # -------------------------------
    # Metrics
    # -------------------------------

    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"R2 Score : {r2:.3f}")
    print(f"RMSE     : {rmse:.3f}")
    print(f"MAE      : {mae:.3f}")

    # -------------------------------
    # Manual Logging
    # -------------------------------

    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("R2", r2)

    mlflow.log_param("Dataset", "Diabetes")
    mlflow.log_param("Model", "RandomForest")

    # -------------------------------
    # Feature Importance Plot
    # -------------------------------

    importance = model.feature_importances_

    plt.figure(figsize=(10,6))
    plt.bar(X.columns, importance)
    plt.xticks(rotation=90)
    plt.title("Feature Importance")
    plt.tight_layout()

    feature_path = "plots/feature_importance.png"

    plt.savefig(feature_path)
    plt.close()

    mlflow.log_artifact(feature_path)

    # -------------------------------
    # Actual vs Prediction
    # -------------------------------

    plt.figure(figsize=(7,6))

    plt.scatter(y_test, predictions)

    plt.xlabel("Actual")

    plt.ylabel("Predicted")

    plt.title("Actual vs Prediction")

    actual_path = "plots/actual_vs_prediction.png"

    plt.savefig(actual_path)

    plt.close()

    mlflow.log_artifact(actual_path)

    # -------------------------------
    # Residual Plot
    # -------------------------------

    residual = y_test - predictions

    plt.figure(figsize=(7,6))

    plt.scatter(predictions, residual)

    plt.axhline(0,color='red')

    plt.xlabel("Prediction")

    plt.ylabel("Residual")

    plt.title("Residual Plot")

    residual_path = "plots/residual_plot.png"

    plt.savefig(residual_path)

    plt.close()

    mlflow.log_artifact(residual_path)

    # -------------------------------
    # 3D Interactive Plot
    # -------------------------------

    df = X_test.copy()

    df["Actual"] = y_test.values

    df["Prediction"] = predictions

    fig = px.scatter_3d(
        df,
        x="bmi",
        y="bp",
        z="Prediction",
        color="Actual",
        title="3D Diabetes Prediction"
    )

    html_path = "plots/diabetes_3d_plot.html"

    fig.write_html(html_path)

    mlflow.log_artifact(html_path)

    # -------------------------------
    # Save Model
    # -------------------------------

    mlflow.sklearn.log_model(
        model,
        artifact_path="RandomForest_Model"
    )

print("\nProject Completed Successfully.")
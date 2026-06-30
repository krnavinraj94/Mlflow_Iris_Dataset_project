# Import all required libraries
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Set Experiment
mlflow.set_experiment("Iris-Classification")
print("⚠️ Experiment is all set")

# Load Data
iris = load_iris()

X = iris.data
y = iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=42
)

print("⚠️: Training Samples:", len(X_train))
print("⚠️: Testing Samples:", len(X_test))

# Model Parameters
params = {
    "solver": "lbfgs",
    "max_iter": 100,
    "random_state": 42
}

# Start MLflow Run
with mlflow.start_run(run_name="baseline") as run:

    # Log Parameters
    mlflow.log_params(params)

    # Train Model
    logistic_model = LogisticRegression(**params)
    logistic_model.fit(X_train, y_train)

    # Prediction
    y_pred = logistic_model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)

    # Log Metric
    mlflow.log_metric("accuracy", accuracy)

    # Log Model
    model_info = mlflow.sklearn.log_model(
        sk_model=logistic_model,
        name="logistic_model",
        registered_model_name="Iris_Classifier"
    )

    # ----------------------------
    # Create 3D Scatter Plot
    # ----------------------------
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    scatter = ax.scatter(
        X[:, 0],           # Sepal Length
        X[:, 1],           # Sepal Width
        X[:, 2],           # Petal Length
        c=y,
        cmap="viridis",
        s=70
    )

    ax.set_title("3D Visualization of Iris Dataset")

    ax.set_xlabel("Sepal Length")
    ax.set_ylabel("Sepal Width")
    ax.set_zlabel("Petal Length")

    legend = ax.legend(
        *scatter.legend_elements(),
        title="Species"
    )

    ax.add_artist(legend)

    plt.savefig("iris_3d_plot.png")
    plt.close()

    # Log image to MLflow
    mlflow.log_artifact("iris_3d_plot.png")

    print("Baseline Accuracy:", accuracy)
    print("Run ID:", run.info.run_id)
    print("Model URI:", model_info.model_uri)

print("\n✅ Training Completed Successfully!")


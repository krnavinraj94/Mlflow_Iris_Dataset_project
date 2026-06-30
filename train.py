# Import all required libraries
import mlflow
import mlflow.sklearn
import mlflow.genai
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Set tracking URI to SQLite (required for Prompt Registry / genai features)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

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
        artifact_path="logistic_model",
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

    # ----------------------------
    # Register a Prompt for Explaining Predictions
    # ----------------------------
    prompt = mlflow.genai.register_prompt(
        name="iris-prediction-explainer",
        template="""You are a botanist assistant explaining a machine learning prediction.

A logistic regression model predicted the species **{{predicted_species}}** for an Iris flower with these measurements:
- Sepal length: {{sepal_length}} cm
- Sepal width: {{sepal_width}} cm
- Petal length: {{petal_length}} cm
- Petal width: {{petal_width}} cm

The model's overall test accuracy was {{model_accuracy}}. Explain in 2-3 sentences why these measurements are consistent with {{predicted_species}}, referencing typical characteristics of that species.""",
        commit_message=f"Prompt for baseline logistic regression run (acc={accuracy:.4f})",
        tags={
            "task": "explanation",
            "dataset": "iris",
            "model_type": "logistic_regression",
            "run_id": run.info.run_id
        },
    )

    print("Baseline Accuracy:", accuracy)
    print("Run ID:", run.info.run_id)
    print("Model URI:", model_info.model_uri)
    print("✅ Prompt registered:", prompt.uri)

print("\n✅ Training Completed Successfully!")

# ----------------------------
# Use the Registered Prompt to Explain a Prediction
# ----------------------------
species_names = iris.target_names
sample_idx = 0
sample = X_test[sample_idx]
predicted_class = y_pred[sample_idx]

loaded_prompt = mlflow.genai.load_prompt(prompt.uri)

formatted_text = loaded_prompt.format(
    predicted_species=species_names[predicted_class],
    sepal_length=sample[0],
    sepal_width=sample[1],
    petal_length=sample[2],
    petal_width=sample[3],
    model_accuracy=f"{accuracy:.2%}"
)

print("\n📝 Generated Explanation Prompt:\n")
print(formatted_text)
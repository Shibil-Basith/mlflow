# MLflow on AWS EC2 – End-to-End MLOps Demo

A hands-on MLOps demonstration that uses **one Iris flower classification use case** and two separate MLflow experiments:

1. **Iris-Logistic-Regression** – Logistic Regression classifier
2. **Iris-Random-Forest** – Random Forest classifier

Both experiments use the same dataset and train/test split. MLflow records their parameters, metrics, and model artifacts. The script compares their accuracy and registers the best-performing model.

The demo runs on an AWS EC2 Ubuntu instance and then serves the registered model through MLflow's model-serving API.

---

## 1. Architecture

```text
                 AWS EC2 – Ubuntu
┌─────────────────────────────────────────────────────────┐
│                                                         │
│  train.py                                               │
│     │                                                   │
│     ├── Iris-Logistic-Regression experiment             │
│     │       └── Parameters, accuracy, model artifact    │
│     │                                                   │
│     └── Iris-Random-Forest experiment                   │
│             └── Parameters, accuracy, model artifact    │
│                          │                              │
│                          ▼                              │
│                  MLflow Tracking Server                 │
│                    ├── SQLite database                  │
│                    └── Local artifact storage           │
│                          │                              │
│                          ▼                              │
│                    Model Registry                       │
│                    └── IrisClassifier                   │
│                          │                              │
│                          ▼                              │
│                  MLflow Model Serving                   │
│                    └── Prediction API                   │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

## 2. Requirements

- AWS account
- Ubuntu 24.04 EC2 instance (a small instance is sufficient for this demo)
- SSH access to the instance
- Python 3 and pip
- Internet access to install Python packages

### EC2 security group

Add inbound rules for the demo ports. For classroom use, restrict the source to your own public IP or the required trusted network rather than exposing these services to everyone.

| Port | Purpose | Source recommendation |
|---|---|---|
| 22 | SSH | Your IP only |
| 5000 | MLflow UI and tracking API | Your IP / trusted network |
| 1234 | Model prediction API | Your IP / trusted network |

Do not expose the MLflow tracking server or prediction API publicly without appropriate authentication and network controls. The basic demo server configuration below does not add authentication or TLS.

---

## 3. Connect to EC2

From your local machine:

```bash
ssh -i your-key.pem ubuntu@EC2-PUBLIC-IP
```

Update the instance:

```bash
sudo apt update
sudo apt upgrade -y
```

Install Python tools:

```bash
sudo apt install -y python3 python3-pip python3-venv
```

Check Python:

```bash
python3 --version
pip3 --version
```

## 4. Create the project

```bash
mkdir mlflow-demo
cd mlflow-demo
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install mlflow scikit-learn pandas numpy
```

Check MLflow:

```bash
mlflow --version
```

---

## 5. Start the MLflow tracking server

Start the server from the project directory:

```bash
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./artifacts \
  --allowed-hosts "*" \
  --cors-allowed-origins "*"

```

Keep this terminal running.

Open the MLflow UI in your browser:

```text
http://EC2-PUBLIC-IP:5000
```

**What these options mean:**

- `--host 0.0.0.0`: makes the server listen on the EC2 network interfaces.
- `--port 5000`: sets the MLflow UI and tracking API port.
- `--backend-store-uri`: stores tracking metadata in a local SQLite database.
- `--artifacts-destination`: stores model and other run artifacts in the project's local `artifacts` directory.

For this demo, keep the server running while training and serving the model. The SQLite database and artifact directory are local to this EC2 instance.

> **Note:** This is a classroom/demo configuration, not a production-secure MLflow deployment. Use authentication, HTTPS, access restrictions, durable storage and appropriate server configuration before using MLflow in a shared or production environment.

---

## 6. Create the training script

Open another SSH terminal and connect to the same EC2 instance.

Go to the project directory and activate the virtual environment:

```bash
cd mlflow-demo
source venv/bin/activate
```

Create `train.py`:

```python
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Connect to the MLflow tracking server on this EC2 instance.
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Load the Iris dataset.
iris = load_iris()
X = iris.data
y = iris.target

# Use the same train/test split for both algorithms.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Define two models and two separate MLflow experiments.
models = [
    {
        "experiment": "Iris-Logistic-Regression",
        "name": "LogisticRegression",
        "model": LogisticRegression(max_iter=500)
    },
    {
        "experiment": "Iris-Random-Forest",
        "name": "RandomForest",
        "model": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }
]

results = []

for item in models:

    # Select a separate experiment for each algorithm.
    mlflow.set_experiment(item["experiment"])

    with mlflow.start_run(run_name=item["name"]):

        model = item["model"]

        # Train the model.
        model.fit(X_train, y_train)

        # Generate predictions and calculate accuracy.
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # Record parameters and metric in MLflow.
        mlflow.log_param("algorithm", item["name"])
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_metric("accuracy", accuracy)

        # Log the trained model as an artifact with trusted tree types and input schema.
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        # Save the run details for comparison.
        results.append({
            "experiment": item["experiment"],
            "name": item["name"],
            "accuracy": accuracy,
            "run_id": mlflow.active_run().info.run_id
        })

        print(f"{item['name']} Accuracy: {accuracy:.4f}")

# Display the comparison.
print("\nMODEL COMPARISON")

for result in results:
    print(
        f"{result['name']}: "
        f"{result['accuracy']:.4f}"
    )

# Select the model with the highest accuracy.
best = max(results, key=lambda x: x["accuracy"])

print("\nBEST MODEL:", best["name"])
print("BEST ACCURACY:", best["accuracy"])

# Register the best model in the MLflow Model Registry.
mlflow.register_model(
    model_uri=f"runs:/{best['run_id']}/model",
    name="IrisClassifier"
)

print("\nBest model registered successfully!")

```

Run the training script:

```bash
python train.py
```

The script will:

1. Load the Iris dataset.
2. Split the dataset into training and testing data.
3. Train Logistic Regression under the first experiment.
4. Train Random Forest under the second experiment.
5. Log parameters, accuracy and model artifacts.
6. Compare both model results.
7. Register the model with the higher accuracy as `IrisClassifier`.

The exact accuracy and selected model are determined by the run results.

---

## 7. Explore the MLflow UI

Open:

```text
http://EC2-PUBLIC-IP:5000
```

You should see two separate experiments:

| Experiment | Algorithm |
|---|---|
| Iris-Logistic-Regression | Logistic Regression |
| Iris-Random-Forest | Random Forest |

Open each experiment and explore:

- Runs
- Parameters
- Metrics
- Artifacts
- Run details

### Concepts to explain

**Experiment:** An MLflow workspace used to organize related training runs.

**Run:** One execution of a model-training process.

**Parameters:** Values used to configure the training process, such as the algorithm and number of estimators.

**Metrics:** Measurements used to evaluate a model, such as accuracy.

**Artifacts:** Files generated during a run, including saved model files.

---

## 8. Explore the Model Registry

In the MLflow UI, open the **Models** section.

Find the registered model:

```text
IrisClassifier
```

Explore:

- Model name
- Model version
- Source run
- Model artifacts

The training script registers the best-performing model as the first available version in a fresh registry.

If you run the training script again, MLflow may create another version of the registered model.

---

## 9. Deploy the registered model

In the second EC2 terminal, make sure the virtual environment is active:

```bash
cd mlflow-demo
source venv/bin/activate
```

Start MLflow model serving:

```bash
mlflow models serve \
  -m "models:/IrisClassifier/1" \
  --host 0.0.0.0 \
  --port 1234 \
  --env-manager local
```

This starts a prediction API on port `1234`.

If the registered model has a different version, replace `1` with the correct version.

The API endpoint is:

```text
http://EC2-PUBLIC-IP:1234/invocations
```

## 10. Test the prediction API

From your local machine or another terminal with access to EC2:

```bash
curl -X POST http://EC2-PUBLIC-IP:1234/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      [5.1, 3.5, 1.4, 0.2]
    ]
  }'
```

A successful response should contain a prediction similar to:

```json
{
  "predictions": [0]
}
```

The Iris dataset uses these class labels:

| Prediction | Flower |
|---|---|
| 0 | Setosa |
| 1 | Versicolor |
| 2 | Virginica |

The prediction value is the model's predicted class index.

---

## 11. Useful commands

Check whether MLflow is listening:

```bash
ss -lntp | grep 5000
```

Check whether the model API is listening:

```bash
ss -lntp | grep 1234
```

Check Python packages:

```bash
pip list
```

List project files:

```bash
ls -lah
```

Check running processes:

```bash
ps aux | grep mlflow
```

Stop a foreground MLflow server using:

```text
Ctrl + C
```

---

## 12. Troubleshooting

| Problem | Possible solution |
|---|---|
| Browser cannot open port 5000 | Check the EC2 security group, instance firewall and MLflow process |
| Connection refused | Confirm that the tracking server is running |
| `ModuleNotFoundError` | Activate the virtual environment and install the dependencies |
| Model not found | Check the registered model name and version |
| Prediction API unavailable | Check port 1234 and the model-serving process |
| Artifact loading fails | Confirm that the artifact directory is available and the MLflow server is running |
| Permission denied | Check ownership and permissions of the project directory |

---

## 13. Student practical tasks

1. Launch an Ubuntu EC2 instance.
2. Install Python and MLflow.
3. Start the MLflow tracking server.
4. Create two experiments for the same Iris classification use case.
5. Train Logistic Regression and Random Forest models.
6. Log parameters, metrics and artifacts.
7. Compare the two experiments using the MLflow UI.
8. Register the best-performing model.
9. Deploy the registered model using MLflow model serving.
10. Test the prediction API using curl or Postman.

---

## 14. Key takeaways

By completing this project, you have demonstrated the main MLflow workflow:

```text
Dataset
   |
   v
Model Training
   |
   v
Experiment Tracking
   |
   v
Model Comparison
   |
   v
Model Registry
   |
   v
Model Serving
   |
   v
Prediction API
```

**Remember:**

- Experiment Tracking records model training activities.
- Model Registry manages model versions.
- Model Serving exposes trained models through an API.
- AWS EC2 provides the compute environment to run this workflow.

## 15. Official documentation

- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
- [MLflow Model Deployment](https://mlflow.org/docs/latest/ml/deployment/)
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)

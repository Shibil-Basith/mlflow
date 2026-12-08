# 🌸 End-to-End Machine Learning with MLflow (Beginner Guide)

Welcome! This project shows how to train a Machine Learning model, save its results neatly, and turn it into a live web service that anyone can use.

---

## 📖 What is MLflow?

When we build a Machine Learning model, we try many different settings to get the best accuracy. Without a tool to organize our work, we quickly lose track of which settings gave the best result, and we end up with messy folders full of files like `model_1.pkl`, `model_final.pkl`, and `model_best.pkl`.

**MLflow** is a free tool that acts like a **smart lab notebook and control center** for Machine Learning.

### Main Purposes of MLflow
1. **Track Experiments:** Automatically saves our settings (parameters), scores (metrics), and trained models every time we run our code.
2. **Manage Models (Model Registry):** Gives our best model a clean name and version number (for example, `IrisClassifier` Version `1`).
3. **Deploy Models:** Turns our saved model into a live API so websites, mobile apps, or other programs can send new data and get instant predictions.

---

## 🏗️ What We Are Building in This Lab

In this lab, we run **two separate servers** on our cloud machine (AWS EC2):

| Server | Port | What It Does |
| :--- | :--- | :--- |
| **1. MLflow Tracking Server** | `5000` | **The Dashboard.** Has a web page where we can view all our training runs, compare accuracy scores, and manage saved models. |
| **2. MLflow Model Server** | `1234` | **The Prediction Engine.** Runs in the background (no web page). It takes flower measurements and returns the predicted Iris species. |

---

## 🚀 Step-by-Step Guide

### Step 1: Install Required Libraries
Open your terminal and install MLflow and Scikit-Learn:

```bash
pip install mlflow scikit-learn requests
```

---

### Step 2: Start the MLflow Tracking Server (Port 5000)
This starts the central dashboard where all experiments and models will be stored.

```bash
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./artifacts \
  --allowed-hosts "*" \
  --cors-allowed-origins "*"
```

* **How to view it:** Open your web browser and go to `http://<YOUR-SERVER-IP>:5000` (or `http://127.0.0.1:5000` if running locally).
* **Keep this terminal open!**

---

### Step 3: Train and Register the Model
Open a **second terminal window**. Tell Python where your MLflow server is running, then run your training script (`train.py`).

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python train.py
```

#### Example `train.py` Code
If you need a simple training script to log and register `IrisClassifier`, save this as `train.py`:

```python
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Connect to the MLflow Tracking Server
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Iris-Classification")

# 2. Load data and split into train/test sets
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# 3. Start an MLflow run to record everything
with mlflow.start_run():
    n_estimators = 100
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)

    # Calculate accuracy
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # Log parameter, metric, and register the model
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="IrisClassifier"
    )

    print(f"Training complete! Accuracy: {accuracy:.2f}")
```

* Refresh your browser at `http://<YOUR-SERVER-IP>:5000` to see your experiment run and your registered model (`IrisClassifier` Version `1`).

---

### Step 4: Serve the Model as a Live API (Port 1234)
Now we deploy Version `1` of `IrisClassifier` so external apps can ask it for predictions. In your **second terminal**, run:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

mlflow models serve \
  -m "models:/IrisClassifier/1" \
  --host 0.0.0.0 \
  --port 1234 \
  --env-manager local
```

> **💡 Why do I see `{"detail":"Not Found"}` in my browser on port `1234`?**  
> This is completely normal! Port `1234` is an **API for software**, not a website for humans. It only listens for data sent to `/invocations` or health checks at `/ping`.

---

### Step 5: Test Your Live Model (Get Predictions!)
Open a **third terminal** (or run this from any student's laptop) to send flower measurements (`[sepal_length, sepal_width, petal_length, petal_width]`) to your live server.

#### Option A: Using `curl` in the Terminal
```bash
curl -X POST http://<YOUR-SERVER-IP>:1234/invocations \
  -H "Content-Type: application/json" \
  -d '{"inputs": [[5.1, 3.5, 1.4, 0.2]]}'
```

#### Option B: Using Python
```python
import requests

url = "http://<YOUR-SERVER-IP>:1234/invocations"
flower_data = {
    "inputs": [[5.1, 3.5, 1.4, 0.2]]
}

response = requests.post(url, json=flower_data)
print("Predicted Class:", response.json())
```

#### Expected Output
```json
{"predictions":}
```
*(Class `0` = Iris Setosa, `1` = Iris Versicolor, `2` = Iris Virginica)*

---

## ❓ Quick Troubleshooting

* **Page won't load on AWS EC2:** Make sure your EC2 **Security Group** allows Inbound TCP traffic on ports **`5000`** and **`1234`**.
* **Model not found error:** Make sure you ran `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000` in the same terminal before starting `mlflow models serve`.

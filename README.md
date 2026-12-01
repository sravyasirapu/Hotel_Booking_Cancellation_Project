# 🏨 Hotel Booking Cancellation Prediction – MLOps Project

An end-to-end Machine Learning and MLOps project that predicts whether a hotel booking is likely to be canceled. The project covers data processing, feature engineering, model training, evaluation, experiment tracking, drift monitoring, automated retraining workflows, Docker containerization, and cloud deployment.

## 🚀 Live Application

**[Open HotelGuard – Live Prediction App](https://hotelbookingcancellationproject-fb4jfokebanuhqxjpihhwz.streamlit.app/)**

## 📌 Project Overview

Hotel booking cancellations can affect revenue, room availability, and operational planning. This project uses machine learning to identify bookings that are likely to be canceled, helping hotels make more informed decisions.

HotelGuard provides an interactive application where users can enter booking details and receive cancellation predictions.

## ✨ Key Features

- **Live Prediction:** Predict whether a hotel booking is likely to be canceled or confirmed.
- **Dashboard:** Explore booking and prediction insights.
- **Model Analytics:** View model performance metrics and candidate model comparisons.
- **Drift Monitoring:** Monitor changes in incoming booking data against reference training data.
- **ML Pipeline:** Automated five-stage machine learning pipeline using DVC.
- **Experiment Tracking:** Track machine learning experiments using MLflow.
- **Automated Testing:** Validate data, model functionality, and monitoring components using Pytest.
- **CI/CD:** Automate pipeline execution, testing, and Docker image building through GitHub Actions.
- **Scheduled Monitoring:** Run scheduled drift monitoring and support conditional model retraining.
- **Docker Support:** Run the application inside a Docker container.
- **Cloud Deployment:** Access the application through Streamlit Community Cloud.

## 🛠️ Technology Stack

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Statistical Analysis | SciPy |
| Experiment Tracking | MLflow |
| Pipeline Management | DVC |
| Application | Streamlit |
| Model Serialization | Joblib |
| Containerization | Docker |
| Testing | Pytest |
| Version Control | Git and GitHub |
| CI/CD | GitHub Actions |
| Deployment | Streamlit Community Cloud |

## 📂 Project Structure

```text
Hotel_Booking_Cancellation_Project/
│
├── .github/
│   └── workflows/
│       ├── main.yaml
│       └── scheduled_drift_retrain.yaml
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-docker.txt
├── dvc.yaml
├── dvc.lock
│
├── data/
│   ├── raw/
│   ├── ingested/
│   ├── processed/
│   └── reference/
│
├── models/
│
├── reports/
│   └── reference/
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
│
└── tests/
    ├── test_data.py
    ├── test_model.py
    └── test_monitoring.py
```

*Note: Generated model artifacts, processed datasets, and reports are managed through the DVC pipeline. Some generated files may not be stored directly in Git.*

## 🔄 Machine Learning Pipeline

The project uses DVC to manage a five-stage machine learning pipeline:

1. **Data Ingestion:** Load and validate the hotel booking dataset.
2. **Data Preprocessing:** Clean and prepare the data.
3. **Feature Engineering:** Transform features for machine learning.
4. **Model Building:** Train and compare candidate machine learning models.
5. **Model Evaluation:** Evaluate model performance and save the selected final model.

Run the complete pipeline using:

```bash
dvc repro
```

## 📊 Model Performance

The selected deployment model is a **Decision Tree Classifier**.

| Metric | Score |
|---|---:|
| Accuracy | 0.7775 |
| F1 Score | 0.6762 |
| ROC AUC | 0.8792 |

These results are based on the project's evaluation dataset.

## 📈 Model Monitoring

The project includes a drift monitoring module that compares incoming booking data with the reference training dataset.

Monitoring features include:

- Statistical distribution comparison using the Kolmogorov–Smirnov test.
- Feature-level drift detection.
- Drift share calculation.
- Logging of production inference data.
- Drift report generation.

## 🔁 CI/CD and Automated Retraining

GitHub Actions automates important parts of the MLOps lifecycle.

### Hotel Booking Cancellation CI/CD

The main workflow performs:

1. Dependency installation.
2. DVC pipeline execution.
3. Automated testing.
4. Drift monitoring.
5. Docker image build and container validation.
6. Artifact upload.

### Scheduled Drift Monitoring and Retraining

The scheduled workflow supports:

- Weekly drift monitoring.
- Manual workflow execution.
- Simulated drift testing.
- Conditional model retraining when the drift condition is met.
- Manual forced retraining.
- Model metrics validation.
- Automated tests after retraining.
- Uploading retrained model artifacts.

Both workflows can be monitored through the repository's GitHub Actions tab.

**[View GitHub Actions](https://github.com/sravyasirapu/Hotel_Booking_Cancellation_Project/actions)**

## 🧪 Testing

The project includes automated tests for data validation, model functionality, and drift monitoring.

Run the tests using:

```bash
pytest -v
```

The project currently includes 12 automated tests.

## 🐳 Run with Docker

### 1. Build the Docker image

```bash
docker build -t hotelguard:latest .
```

### 2. Run the container

```bash
docker run -d -p 8501:8501 --name hotelguard-app hotelguard:latest
```

### 3. Open the application

Visit:

```text
http://localhost:8501
```

### 4. Stop the container

```bash
docker stop hotelguard-app
```

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/sravyasirapu/Hotel_Booking_Cancellation_Project.git
```

### 2. Navigate to the project directory

```bash
cd Hotel_Booking_Cancellation_Project
```

### 3. Create a virtual environment

```bash
python -m venv myenv
```

### 4. Activate the environment (Windows)

```bash
myenv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Start the Streamlit application

```bash
streamlit run app.py
```

## 📌 Future Improvements

- Add more advanced production monitoring and alerting.
- Explore additional classification algorithms and hyperparameter optimization.
- Track model performance over time using real production outcomes.
- Improve retraining validation and model promotion strategies.

## 👩‍💻 Author

**Sravya Sirapu**

GitHub: [@sravyasirapu](https://github.com/sravyasirapu)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!

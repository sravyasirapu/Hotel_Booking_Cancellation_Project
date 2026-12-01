# 🏨 Hotel Booking Cancellation Prediction – MLOps Project

An end-to-end Machine Learning and MLOps project that predicts whether a hotel booking is likely to be canceled. The project includes data processing, feature engineering, model training, evaluation, drift monitoring, Docker containerization, and deployment using Streamlit Community Cloud.

## 🚀 Live Application

**[Open HotelGuard – Live Prediction App](https://hotelbookingcancellationproject-fb4jfokebanuhqxjpihhwz.streamlit.app/)**

## 📌 Project Overview

Hotel booking cancellations can affect revenue, room availability, and operational planning. This project uses machine learning to identify bookings that are likely to be canceled, helping hotels make more informed decisions.

The application provides an interactive interface where users can enter booking details and receive cancellation predictions.

## ✨ Key Features

- **Live Prediction:** Predict whether a hotel booking is likely to be canceled or confirmed.
- **Dashboard:** Explore booking and prediction insights.
- **Model Analytics:** View model performance metrics and candidate model comparisons.
- **Drift Monitoring:** Monitor changes in incoming booking data against reference training data.
- **ML Pipeline:** Automated multi-stage pipeline using DVC.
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
| Deployment | Streamlit Community Cloud |

## 📂 Project Structure

```text
Hotel_Cancellation_Project/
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
│   └── processed/
│
├── models/
│   ├── final_model.pkl
│   └── input_schema.json
│
├── reports/
│   ├── model_comparison.csv
│   └── metrics/
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── evaluation.py
│   └── monitor_drift.py
│
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_monitoring.py
│
└── .streamlit/
    └── config.toml
```

*Note: This is a simplified representation of the project structure.*

## 🔄 Machine Learning Pipeline

The project uses DVC to manage a five-stage machine learning pipeline:

1. **Data Ingestion:** Load and validate the hotel booking dataset.
2. **Preprocessing:** Clean and prepare the raw data.
3. **Feature Engineering:** Transform features for machine learning.
4. **Model Building:** Train and compare candidate models.
5. **Model Evaluation:** Evaluate model performance and save the final model.

Run the complete pipeline using:

```bash
dvc repro
```

## 📊 Model Performance

The selected model is a **Decision Tree Classifier**.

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

## 🧪 Testing

The project includes automated tests for data validation, model functionality, and drift monitoring.

Run the tests using:

```bash
pytest -v
```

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

- Integrate automated model retraining when significant drift is detected.
- Add continuous integration and continuous deployment workflows.
- Expand monitoring with additional production performance metrics.
- Explore advanced classification algorithms and hyperparameter optimization.

## 👩‍💻 Author

**Sravya Sirapu**

GitHub: [@sravyasirapu](https://github.com/sravyasirapu)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!

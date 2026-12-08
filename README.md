# OVERHEAT – Predictive Maintenance AI

An Industrial IoT Predictive Maintenance project that analyzes sensor telemetry data and explores machine learning techniques to identify potential equipment failures.

## 📌 Project Overview

OVERHEAT is a Predictive Maintenance system developed to analyze industrial machine sensor data and support early identification of potential equipment failures.

In traditional maintenance approaches, machines are often inspected at fixed intervals or repaired after a breakdown. These approaches can lead to unnecessary maintenance costs, unexpected downtime, and operational disruptions.

This project uses historical IoT sensor telemetry data, including temperature, vibration, and voltage readings, to explore patterns associated with equipment failures. A Machine Learning model is developed using Random Forest, and an interactive dashboard built with Streamlit and Plotly provides a visual interface for exploring sensor data and model-related insights.

The project demonstrates how data analytics and machine learning can contribute to smarter industrial maintenance practices.

## 🎯 Project Objectives

- Analyze industrial IoT sensor telemetry data.
- Understand machine operating conditions through sensor readings.
- Perform data preprocessing and feature engineering.
- Explore patterns related to equipment failures.
- Develop a Machine Learning classification model.
- Build an interactive dashboard for data visualization and analysis.
- Evaluate model performance using appropriate classification metrics.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| ML Algorithm | Random Forest Classifier |
| Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📂 Dataset Description

The project uses industrial IoT sensor telemetry data containing approximately 10,000 hourly records.

**Important features include:**

- `Timestamp` – Date and time of sensor readings.
- `Sensor_Temp_C` – Machine temperature readings in Celsius.
- `Sensor_Vibration_mm` – Machine vibration measurements.
- `Sensor_Voltage_V` – Machine voltage readings.
- `Catastrophic_Failure` – Indicates whether a catastrophic failure was recorded.

The dataset is used to explore machine operating conditions and failure-related patterns.

## ⚙️ Project Workflow

1. **Data Collection:** Load the industrial IoT sensor telemetry dataset.
2. **Data Preprocessing:** Inspect the dataset, handle missing values where required, and prepare the data for analysis.
3. **Exploratory Data Analysis:** Analyze sensor readings and identify patterns using statistical analysis and visualizations.
4. **Feature Engineering:** Create additional features, including rolling temperature averages and rolling vibration standard deviations.
5. **Target Preparation:** Create a future failure prediction target using time-shifted failure labels.
6. **Model Development:** Train a Random Forest Classifier using the prepared sensor features.
7. **Model Evaluation:** Evaluate the model using classification metrics and a confusion matrix.
8. **Dashboard Development:** Build an interactive Streamlit dashboard using Plotly visualizations.

## 🤖 Machine Learning Model

**Algorithm:** Random Forest Classifier

The Random Forest algorithm is used as a classification approach to explore relationships between sensor measurements and future equipment failure labels.

Key implementation steps:

- Feature selection and engineering.
- Chronological training and testing split.
- Model training with class imbalance handling using `class_weight='balanced'`.
- Prediction and performance evaluation.

**Model Evaluation Note:**

The dataset contains a highly imbalanced target, with very few failure records compared to normal records. Although the current model achieved approximately 99.85% accuracy, it did not correctly identify the actual failure cases in the test set.

Therefore, accuracy alone is not a reliable indicator of model performance for this dataset. Failure-class precision, recall, F1-score, confusion matrix, and Precision-Recall AUC should also be considered.

Improving the model's ability to detect rare failure events is an important area for future development.

## 📊 Dashboard Features

The interactive dashboard is developed using Streamlit and Plotly.

It provides a visual interface to explore:

- Industrial sensor telemetry data.
- Machine temperature trends.
- Vibration and voltage patterns.
- Sensor-based data visualizations.
- Predictive maintenance-related insights.

## 📁 Project Structure

```text
OVERHEAT-Predictive-Maintenance-AI/
│
├── predictive maintenance final.ipynb
│
├── iot_sensor_telemetry.csv
├── iot_sensor_telemetry_processed.csv
│
├── DashBoard/
│   ├── app.py
│   ├── iot_sensor_telemetry_processed.csv
│   └── requirements.txt
│
├── ScreenShots/
│
└── LICENSE
```

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/simhadri118/OVERHEAT-Predictive-Maintenance-AI.git
```

### 2. Navigate to the Project Directory

```bash
cd OVERHEAT-Predictive-Maintenance-AI
```

### 3. Install Dependencies

```bash
pip install -r DashBoard/requirements.txt
```

### 4. Run the Streamlit Dashboard

```bash
cd DashBoard
streamlit run app.py
```

The dashboard will open in your default web browser.

### 5. Explore the Jupyter Notebook

Open `predictive maintenance final.ipynb` using Jupyter Notebook or VS Code to explore the data preprocessing, exploratory data analysis, feature engineering, model training, and evaluation process.

## 🔮 Future Enhancements

- Experiment with additional classification algorithms such as XGBoost and Logistic Regression.
- Improve rare failure-event detection.
- Perform hyperparameter tuning and decision-threshold optimization.
- Evaluate models using Precision-Recall AUC and other suitable metrics.
- Explore real-time IoT sensor data integration.
- Enhance dashboard functionality and predictive maintenance insights.

## 👨‍💻 Author

**Simhadri Itrajula**

B.Tech – Artificial Intelligence and Data Science

Parul University, Vadodara, Gujarat, India

- GitHub: [simhadri118](https://github.com/simhadri118)

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

*Developed as an Industrial IoT Predictive Maintenance and Machine Learning project.*

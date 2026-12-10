Diabetes Prediction Web Application

An end-to-end Machine Learning web application built with Python, Scikit-Learn, and Flask that predicts whether a patient is Diabetic or Non-Diabetic based on diagnostic health metrics. Configured for cloud deployment on AWS Elastic Beanstalk.

Project Structure

├── .ebextensions/
│ └── python.config # AWS Elastic Beanstalk WSGI configuration
├── Dataset/
│ └── diabetes.csv # Pima Indians Diabetes Dataset
├── Model/
│ ├── modelforpredection.pkl # Trained Logistic Regression model (GridSearchCV)
│ └── standardScalar.pkl # Fitted StandardScaler object
├── templates/
│ ├── index.html # Input form UI for patient diagnostic values
│ └── single_prediction.html # Prediction result display page
├── application.py # Flask web server & prediction routes
├── main.py # Data preprocessing, model training & hyperparameter tuning
├── requirements.txt # Python dependencies
└── README.md

Features & Machine Learning Pipeline

1. Data Preprocessing (main.py):
   • Replaces invalid 0 entries in Glucose, BloodPressure, SkinThickness, Insulin, and BMI with their respective column means.
   • Splits data into training (75%) and testing (25%) sets (random_state=0).
   • Standardizes numerical features using StandardScaler.
2. Model Training & Tuning (main.py):
   • Uses Logistic Regression optimized with 10-fold GridSearchCV across penalty types (l1, l2), regularization strengths (C), and solvers (newton-cg, lbfgs, liblinear).
   • Serializes both the scaler and tuned classifier using pickle.
3. Web Interface (application.py):
   • Collects 8 medical input features (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age) via a web form and returns real-time predictions.

How to Run Locally

1. Clone the repository:bash
   git clone https://github.com
   cd Diabetes-Prediction-
   
2. Install dependencies:bash
   pip install -r requirements.txt
   
3. (Optional) Retrain the model:bash
   python main.py
   
4. Start the Flask application:bash
   python application.py
   
   Open http://127.0.0.1:5000 in your browser to test predictions.

AWS Elastic Beanstalk Deployment

This repository includes .ebextensions/python.config configured with WSGIPath: application:application. You can zip the project contents (or connect via AWS CodePipeline) and deploy directly to an AWS Elastic Beanstalk Python environment.

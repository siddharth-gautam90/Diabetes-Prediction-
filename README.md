End-to-End Diabetes Risk Prediction System

An end-to-end Machine Learning web application that predicts diabetes risk from clinical diagnostic metrics. Built with Python, Scikit-Learn, and Flask, and architected for cloud deployment on AWS Elastic Beanstalk.

Overview & Business Problem

Early detection of diabetes enables timely medical intervention and lifestyle management. This project implements a complete supervised classification pipeline—from handling missing clinical measurements and feature scaling to hyperparameter optimization and real-time web inference—allowing users to input patient health metrics and receive immediate risk predictions.

Tech Stack

• Programming & Data Analysis: Python, Pandas, NumPy
• Machine Learning: Scikit-Learn (StandardScaler, LogisticRegression, GridSearchCV)
• Web Framework & Frontend: Flask, HTML5, CSS3, Jinja2
• Cloud & DevOps: AWS Elastic Beanstalk (.ebextensions), Git, GitHub

Machine Learning Architecture & Pipeline

1. Data Cleaning & Imputation (main.py):
   • Handled missing physiological readings encoded as 0 across Glucose, BloodPressure, SkinThickness, Insulin, and BMI using column-mean imputation.
   • Evaluated feature distributions and outliers across 768 patient records (diabetes.csv).
2. Feature Engineering & Scaling:
   • Partitioned data into a 75/25 train-test split (random_state=0).
   • Applied StandardScaler fit exclusively on training data to prevent data leakage, serializing the scaler (standardScalar.pkl) for consistent inference-time transformation.
3. Hyperparameter Optimization:
   • Trained a Logistic Regression classifier tuned via 10-fold Cross-Validation (GridSearchCV), searching across L1/L2 regularization penalties, regularization strengths (C from 0.001 to 1000), and solvers (newton-cg, lbfgs, liblinear).
   • Evaluated performance using Confusion Matrix, Accuracy, Precision, Recall, and F1-Score.
4. Production Inference (application.py):
   • Built a lightweight REST/web interface with Flask that validates user inputs, transforms features via the saved scaler, and serves low-latency predictions.

Project Structure

Hide Code
Download diagram SVG
ASCII
├── .ebextensions/
│ └── python.config # AWS Elastic Beanstalk WSGI entry-point configuration
├── Dataset/
│ └── diabetes.csv # Pima Indians Diabetes diagnostic dataset (768 records, 8 features)
├── Model/
│ ├── modelforpredection.pkl # Serialized GridSearchCV Logistic Regression model
│ └── standardScalar.pkl # Serialized StandardScaler pipeline
├── templates/
│ ├── index.html # Responsive patient diagnostic input form
│ └── single_prediction.html # Dynamic prediction result view
├── application.py # Flask server & prediction endpoint (/prediction)
├── main.py # End-to-end preprocessing, training & evaluation script
├── requirements.txt # Production dependencies
└── README.md
Use code with caution.

Input Features

Feature Description Unit
Pregnancies
Number of times pregnant Count
Glucose
Plasma glucose concentration (2-hour oral glucose tolerance test) mg/dL
BloodPressure
Diastolic blood pressure mm Hg
SkinThickness
Triceps skinfold thickness mm
Insulin
2-Hour serum insulin mu U/ml
BMI
Body mass index (weight in kg / (height in m)²) kg/m²
DiabetesPedigreeFunction
Genetic diabetes likelihood score based on family history Score
Age
Age of the patient Years

Local Setup & Installation

1. Clone the repository:bash
   git clone https://github.com
   cd Diabetes-Prediction-
   Use code with caution.
2. Create a virtual environment and install dependencies:bash
   python -m venv venv
   source venv/bin/activate # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   Use code with caution.
3. (Optional) Retrain the model pipeline:bash
   python main.py
   Use code with caution.
4. Launch the Flask web server:bash
   python application.py
   Use code with caution.
   Navigate to http://127.0.0.1:5000 in your browser.

Cloud Deployment (AWS Elastic Beanstalk)

The repository is production-ready for AWS Elastic Beanstalk:
• .ebextensions/python.config configures WSGIPath: application:application for Gunicorn/WSGI server routing.
• requirements.txt pins required packages for automated EC2 environment provisioning.



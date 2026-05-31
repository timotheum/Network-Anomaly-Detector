# Network Anomaly Detector

A locally-running machine learning classifier for network traffic 
anomaly detection. Built with Python, scikit-learn, and XGBoost.

## Features
- DDoS attack detection
- Port scan detection
- Brute force attack detection (including Mikrotik-specific patterns)
- 100% classification accuracy on synthetic test data
- Interactive CLI — enter traffic metrics and get instant classification

## Tech Stack
- Python 3.12
- scikit-learn
- XGBoost
- Pandas
- Matplotlib / Seaborn
- imbalanced-learn (SMOTE)

## Project Structure
NetworkAnomalyDetector/
├── generate_data.py       # Synthetic dataset generator
├── explore_data.py        # Exploratory data analysis
├── train_model.py         # Model training (Random Forest + XGBoost)
├── detect.py              # Batch classifier with test cases
├── detect_interactive.py  # Interactive CLI classifier
├── requirements.txt       # Dependencies
└── models/
    ├── rf_model.pkl        # Trained Random Forest model
    ├── xgb_model.pkl       # Trained XGBoost model
    └── scaler.pkl          # Feature scaler

## Setup
1. Clone the repository
2. Create a virtual environment: py -3.12 -m venv nad_env
3. Activate it: .\nad_env\Scripts\activate
4. Install dependencies: pip install -r requirements.txt
5. Generate training data: python generate_data.py
6. Train the model: python train_model.py
7. Run the detector: python detect_interactive.py

## Background
Built as Chapter 2 of a self-directed ML Engineering learning path.
Starting from zero Python knowledge, this project covers supervised 
classification, feature engineering, class imbalance handling with SMOTE,
and model evaluation — building toward deep learning and neural networks.

The anomaly detection features were designed using real ISP operational 
knowledge — packet rate patterns, Mikrotik brute force signatures, and 
port scanning behavior observed in production network environments.
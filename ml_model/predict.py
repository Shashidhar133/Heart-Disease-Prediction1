import os
import pickle
import pandas as pd


# Get the folder where this file is located
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "ml_model",
    "heart_model.pkl"
)


def predict_heart_disease(data):
    """
    Predict heart disease using the trained ML model.

    data must contain these 13 features:
    age, sex, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal
    """

    # Load trained model
    with open(MODEL_PATH, "rb") as file:
        model_package = pickle.load(file)

    model = model_package["model"]
    scaler = model_package["scaler"]

    features = model_package["features"]

    # Create DataFrame in exactly the same feature order
    input_data = pd.DataFrame(
        [data],
        columns=features
    )

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Probability if available
    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]

    return int(prediction), probability
import os
import pickle

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "heart.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "ml_model",
    "heart_model.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "ml_model"
)


# Load dataset
df = pd.read_csv(DATASET_PATH)

# Features and target
X = df.drop("target", axis=1)
y = df["target"]


# Load trained model package
with open(MODEL_PATH, "rb") as file:
    package = pickle.load(file)


model = package["model"]
scaler = package["scaler"]


# Scale data
X_scaled = scaler.transform(X)


# Same test split used for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Predict
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(
    y_test,
    y_pred
)


print("=" * 50)
print("HEART DISEASE MODEL EVALUATION")
print("=" * 50)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# Save report
report = classification_report(
    y_test,
    y_pred
)


with open(
    os.path.join(
        OUTPUT_DIR,
        "evaluation.txt"
    ),
    "w"
) as file:

    file.write(
        "Heart Disease Prediction Model Evaluation\n"
    )

    file.write(
        "=" * 50
        + "\n\n"
    )

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(
        "Classification Report:\n\n"
    )

    file.write(report)


# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred
)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Disease",
        "Disease"
    ]
)


display.plot()

plt.title(
    "Heart Disease Prediction - Confusion Matrix"
)

plt.tight_layout()


plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

plt.close()


print("\nEvaluation completed.")

print(
    "\nFiles created:"
)

print(
    "ml_model/evaluation.txt"
)

print(
    "ml_model/confusion_matrix.png"
)
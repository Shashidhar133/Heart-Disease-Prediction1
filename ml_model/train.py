import os
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score


# =========================================================
# 1. PATHS
# =========================================================

DATASET_PATH = "dataset/heart.csv"
MODEL_PATH = "ml_model/heart_model.pkl"


# =========================================================
# 2. LOAD DATASET
# =========================================================

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("HEART DISEASE ML MODEL TRAINING")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)


# =========================================================
# 3. REMOVE MISSING VALUES
# =========================================================

df = df.dropna()


# =========================================================
# 4. FEATURES AND TARGET
# =========================================================

X = df.drop("target", axis=1)

y = df["target"]


print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())


# =========================================================
# 5. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# =========================================================
# 6. STANDARDIZATION
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# =========================================================
# 7. CREATE MODELS
# =========================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

    "Support Vector Machine":
        SVC(
            probability=True,
            random_state=42
        )
}


# =========================================================
# 8. TRAIN MODELS
# =========================================================

results = []

best_model = None
best_model_name = None
best_accuracy = 0


for name, model in models.items():

    print("\nTraining:", name)

    model.fit(
        X_train_scaled,
        y_train
    )

    predictions = model.predict(
        X_test_scaled
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    results.append(
        {
            "Model": name,
            "Accuracy": accuracy
        }
    )

    print(
        "Accuracy:",
        f"{accuracy * 100:.2f}%"
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_model_name = name


# =========================================================
# 9. DISPLAY RESULTS
# =========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)


print("\n" + "=" * 60)

print("MODEL COMPARISON")

print("=" * 60)

print(
    results_df.to_string(index=False)
)


# =========================================================
# 10. TRAIN BEST MODEL ON FULL DATASET
# =========================================================

X_scaled = scaler.fit_transform(X)

best_model.fit(
    X_scaled,
    y
)


# =========================================================
# 11. SAVE MODEL PACKAGE
# =========================================================

model_package = {

    "model": best_model,

    "scaler": scaler,

    "features": X.columns.tolist(),

    "model_name": best_model_name,

    "accuracy": best_accuracy
}


os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)


with open(
    MODEL_PATH,
    "wb"
) as file:

    pickle.dump(
        model_package,
        file
    )


# =========================================================
# 12. SAVE COMPARISON RESULTS
# =========================================================

results_df.to_csv(
    "ml_model/model_results.csv",
    index=False
)


# =========================================================
# 13. FINAL OUTPUT
# =========================================================

print("\n" + "=" * 60)

print("TRAINING COMPLETED")

print("=" * 60)

print(
    f"\nBest Model: {best_model_name}"
)

print(
    f"Best Accuracy: {best_accuracy * 100:.2f}%"
)

print(
    f"\nModel saved to: {MODEL_PATH}"
)

print(
    "heart_model.pkl created successfully."
)

print("=" * 60)
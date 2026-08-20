import os
import pickle

import pandas as pd
import matplotlib.pyplot as plt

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

RESULT_FOLDER = "ml_model/comparison_results"

os.makedirs(RESULT_FOLDER, exist_ok=True)


# =========================================================
# 2. LOAD DATASET
# =========================================================

df = pd.read_csv(DATASET_PATH)

df = df.dropna()


# =========================================================
# 3. FEATURES AND TARGET
# =========================================================

X = df.drop("target", axis=1)

y = df["target"]


# =========================================================
# 4. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# =========================================================
# 5. SCALE DATA
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# =========================================================
# 6. CREATE MODELS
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

    "SVM":
        SVC(
            probability=True,
            random_state=42
        )

}


# =========================================================
# 7. TRAIN AND EVALUATE
# =========================================================

results = []


for name, model in models.items():

    print(
        f"\nTraining {name}..."
    )

    # Tree models don't require scaling,
    # but using scaled data here keeps
    # comparison consistent.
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

    results.append({

        "Model": name,

        "Accuracy": accuracy

    })

    print(
        f"{name} Accuracy: "
        f"{accuracy * 100:.2f}%"
    )


# =========================================================
# 8. RESULTS DATAFRAME
# =========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)


print("\n========================================")

print("MODEL COMPARISON")

print("========================================")

print(
    results_df.to_string(index=False)
)


# =========================================================
# 9. SAVE RESULTS
# =========================================================

results_df.to_csv(

    f"{RESULT_FOLDER}/model_comparison.csv",

    index=False

)


# =========================================================
# 10. CREATE BAR CHART
# =========================================================

plt.figure(figsize=(10, 6))


plt.bar(

    results_df["Model"],

    results_df["Accuracy"] * 100

)


plt.title(
    "Heart Disease Model Comparison"
)

plt.xlabel(
    "Machine Learning Model"
)

plt.ylabel(
    "Accuracy (%)"
)


plt.xticks(
    rotation=20
)


plt.ylim(
    0,
    100
)


plt.tight_layout()


plt.savefig(

    f"{RESULT_FOLDER}/model_comparison.png"

)


plt.close()


# =========================================================
# 11. SAVE BEST MODEL
# =========================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]


# Train best model on the complete scaled dataset

X_scaled = scaler.fit_transform(X)

best_model.fit(
    X_scaled,
    y
)


model_package = {

    "model": best_model,

    "scaler": scaler,

    "features": X.columns.tolist(),

    "model_name": best_model_name,

    "accuracy": float(
        results_df.iloc[0]["Accuracy"]
    )

}


with open(

    "ml_model/heart_model.pkl",

    "wb"

) as file:

    pickle.dump(
        model_package,
        file
    )


print("\n========================================")

print(
    f"BEST MODEL: {best_model_name}"
)

print(
    f"BEST ACCURACY: "
    f"{results_df.iloc[0]['Accuracy'] * 100:.2f}%"
)

print(
    "heart_model.pkl updated successfully."
)

print("========================================")
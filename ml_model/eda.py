import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# 1. PATHS
# =========================================================

DATASET_PATH = "dataset/heart.csv"
OUTPUT_FOLDER = "ml_model/eda_results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# =========================================================
# 2. LOAD DATASET
# =========================================================

df = pd.read_csv(DATASET_PATH)


print("=" * 60)
print("HEART DISEASE - EXPLORATORY DATA ANALYSIS")
print("=" * 60)


# =========================================================
# 3. BASIC INFORMATION
# =========================================================

print("\nDataset Shape:")
print(df.shape)


print("\nColumns:")
print(df.columns.tolist())


print("\nFirst 5 Rows:")
print(df.head())


print("\nDataset Information:")
print(df.info())


# =========================================================
# 4. MISSING VALUES
# =========================================================

print("\nMissing Values:")
print(df.isnull().sum())


# =========================================================
# 5. STATISTICAL SUMMARY
# =========================================================

print("\nStatistical Summary:")
print(df.describe())


# Save statistics

df.describe().to_csv(
    f"{OUTPUT_FOLDER}/statistics.csv"
)


# =========================================================
# 6. TARGET DISTRIBUTION
# =========================================================

print("\nTarget Distribution:")
print(df["target"].value_counts())


plt.figure(figsize=(7, 5))

sns.countplot(
    x="target",
    data=df
)

plt.title("Heart Disease Distribution")

plt.xlabel("Heart Disease (0 = No, 1 = Yes)")

plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/target_distribution.png"
)

plt.close()


# =========================================================
# 7. AGE DISTRIBUTION
# =========================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="age",
    bins=20,
    kde=True
)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/age_distribution.png"
)

plt.close()


# =========================================================
# 8. HEART DISEASE BY SEX
# =========================================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="sex",
    hue="target"
)

plt.title("Heart Disease by Sex")

plt.xlabel("Sex (0 = Female, 1 = Male)")

plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/disease_by_sex.png"
)

plt.close()


# =========================================================
# 9. HEART DISEASE BY CHEST PAIN
# =========================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="cp",
    hue="target"
)

plt.title("Heart Disease by Chest Pain Type")

plt.xlabel("Chest Pain Type")

plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/disease_by_chest_pain.png"
)

plt.close()


# =========================================================
# 10. CHOLESTEROL DISTRIBUTION
# =========================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="chol",
    bins=20,
    kde=True
)

plt.title("Cholesterol Distribution")

plt.xlabel("Cholesterol")

plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/cholesterol_distribution.png"
)

plt.close()


# =========================================================
# 11. MAXIMUM HEART RATE
# =========================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="thalach",
    bins=20,
    kde=True
)

plt.title("Maximum Heart Rate Distribution")

plt.xlabel("Maximum Heart Rate")

plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/maximum_heart_rate.png"
)

plt.close()


# =========================================================
# 12. CORRELATION MATRIX
# =========================================================

plt.figure(figsize=(12, 9))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_FOLDER}/correlation_matrix.png"
)

plt.close()


# =========================================================
# 13. FINISHED
# =========================================================

print("\n" + "=" * 60)

print("EDA COMPLETED SUCCESSFULLY")

print("=" * 60)

print("\nEDA files saved inside:")

print(OUTPUT_FOLDER)
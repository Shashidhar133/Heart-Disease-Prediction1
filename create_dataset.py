import pandas as pd

from ucimlrepo import fetch_ucirepo


print("=" * 60)
print("DOWNLOADING UCI HEART DISEASE DATASET")
print("=" * 60)


# ---------------------------------------------------------
# 1. FETCH UCI HEART DISEASE DATASET
# ---------------------------------------------------------

heart_disease = fetch_ucirepo(id=45)


# ---------------------------------------------------------
# 2. GET FEATURES AND TARGET
# ---------------------------------------------------------

X = heart_disease.data.features.copy()

y = heart_disease.data.targets.copy()


print("\nOriginal feature columns:")
print(X.columns.tolist())


print("\nOriginal target columns:")
print(y.columns.tolist())


# ---------------------------------------------------------
# 3. COMBINE FEATURES + TARGET
# ---------------------------------------------------------

df = pd.concat(
    [X, y],
    axis=1
)


# ---------------------------------------------------------
# 4. RENAME COLUMNS
# ---------------------------------------------------------

df = df.rename(
    columns={
        "num": "target"
    }
)


# ---------------------------------------------------------
# 5. KEEP ONLY OUR 14 REQUIRED COLUMNS
# ---------------------------------------------------------

required_columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]


df = df[required_columns]


# ---------------------------------------------------------
# 6. CONVERT NUMERIC COLUMNS
# ---------------------------------------------------------

numeric_columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]


for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ---------------------------------------------------------
# 7. REMOVE ROWS WITH MISSING VALUES
# ---------------------------------------------------------

print("\nMissing values before cleaning:")

print(df.isnull().sum())


df = df.dropna()


# ---------------------------------------------------------
# 8. CONVERT UCI CODES TO YOUR PROJECT CODES
# ---------------------------------------------------------

# UCI cp:
#
# 1 = typical angina
# 2 = atypical angina
# 3 = non-anginal pain
# 4 = asymptomatic
#
# Your project uses:
#
# 0, 1, 2, 3

df["cp"] = df["cp"] - 1


# UCI slope:
#
# 1 = upsloping
# 2 = flat
# 3 = downsloping
#
# Your project uses:
#
# 0, 1, 2

df["slope"] = df["slope"] - 1


# UCI thal:
#
# 3 = normal
# 6 = fixed defect
# 7 = reversible defect
#
# Your project uses:
#
# 0 = normal
# 1 = fixed defect
# 2 = reversible defect

thal_mapping = {
    3: 0,
    6: 1,
    7: 2
}

df["thal"] = df["thal"].map(
    thal_mapping
)


# ---------------------------------------------------------
# 9. CONVERT TARGET TO BINARY
# ---------------------------------------------------------

# UCI:
#
# 0 = no heart disease
# 1,2,3,4 = heart disease
#
# Our project:
#
# 0 = no disease
# 1 = disease

df["target"] = (
    df["target"] > 0
).astype(int)


# ---------------------------------------------------------
# 10. REMOVE ANY ROWS CREATED AS MISSING
# ---------------------------------------------------------

df = df.dropna()


# ---------------------------------------------------------
# 11. CONVERT INTEGER-LIKE COLUMNS
# ---------------------------------------------------------

integer_columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "slope",
    "ca",
    "thal",
    "target"
]


for column in integer_columns:

    df[column] = df[column].astype(int)


# ---------------------------------------------------------
# 12. SAVE DATASET
# ---------------------------------------------------------

output_path = "dataset/heart.csv"


df.to_csv(
    output_path,
    index=False
)


# ---------------------------------------------------------
# 13. DISPLAY FINAL INFORMATION
# ---------------------------------------------------------

print("\n" + "=" * 60)

print("DATASET CREATED SUCCESSFULLY")

print("=" * 60)

print("\nFile:")
print(output_path)

print("\nRows:")
print(len(df))

print("\nColumns:")
print(len(df.columns))

print("\nColumns:")
print(df.columns.tolist())

print("\nTarget distribution:")
print(df["target"].value_counts())

print("\nFirst 5 rows:")
print(df.head())

print("\n" + "=" * 60)
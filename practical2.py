import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("ML Lab dataset.csv", header=None)

# Assign correct column names
df.columns = [
    "roll_no",
    "gender",
    "age",
    "software_engineer",
    "toc",
    "computer_network",
    "machine_learning",
    "data_warehouse",
    "grade",
    "result"
]

# Remove the first row because it contains the original headers
df = df.iloc[1:].copy()

# Remove completely empty rows
df = df.dropna(how="all").reset_index(drop=True)

print("\n" + "=" * 70)
print("1. ORIGINAL DATASET")
print("=" * 70)
print(df)

print("\nShape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())


# ============================================================
# 2. CHECK MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("2. MISSING VALUES")
print("=" * 70)

print(df.isna().sum())


# ============================================================
# 3. REMOVE DUPLICATES
# ============================================================

print("\n" + "=" * 70)
print("3. REMOVE DUPLICATES")
print("=" * 70)

duplicate_count = int(df.duplicated().sum())

print("Duplicates before removal:", duplicate_count)

df = df.drop_duplicates().reset_index(drop=True)

print("Duplicates after removal:", int(df.duplicated().sum()))

print("\nDataset after removing duplicates:")
print(df)


# ============================================================
# 4. CLEAN GENDER VALUES
# ============================================================

print("\n" + "=" * 70)
print("4. GENDER STANDARDIZATION")
print("=" * 70)

print("Gender BEFORE cleaning:")
print(df["gender"].value_counts(dropna=False))


def clean_gender(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value in ("m", "male", "mens"):
        return "Male"

    if value in ("f", "female"):
        return "Female"

    return np.nan


df["gender"] = df["gender"].map(clean_gender)

print("\nGender AFTER standardization:")
print(df["gender"].value_counts(dropna=False))

print("\nDataset after gender standardization:")
print(df)


# ============================================================
# 5. HANDLE MISSING GENDER
# ============================================================

print("\n" + "=" * 70)
print("5. HANDLE MISSING GENDER")
print("=" * 70)

missing_gender = int(df["gender"].isna().sum())

print("Missing gender BEFORE:", missing_gender)

gender_mode = str(df["gender"].mode().iloc[0])

df["gender"] = df["gender"].fillna(gender_mode)

print("Mode used:", gender_mode)

print("Missing gender AFTER:", int(df["gender"].isna().sum()))

print("\nDataset after handling missing gender:")
print(df)


# ============================================================
# 6. CONVERT AGE TO NUMERIC
# ============================================================

print("\n" + "=" * 70)
print("6. AGE CONVERSION")
print("=" * 70)

print("Age BEFORE conversion:")
print(df["age"].tolist())


def clean_age(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value == "nineteen":
        return 19

    try:
        return float(value)
    except ValueError:
        return np.nan


df["age"] = df["age"].map(clean_age)

print("\nAge AFTER conversion:")
print(df["age"].tolist())


# ============================================================
# 7. HANDLE INVALID AGE
# ============================================================

print("\n" + "=" * 70)
print("7. HANDLE INVALID AGE")
print("=" * 70)

invalid_age_mask = (
    df["age"].notna()
    & ~df["age"].between(18, 25)
)

invalid_age_values = df.loc[
    invalid_age_mask,
    "age"
].tolist()

print("Invalid age values:")
print(invalid_age_values)

df.loc[invalid_age_mask, "age"] = np.nan

age_median = float(df["age"].median())

df["age"] = df["age"].fillna(age_median)

print("\nMedian age used:", age_median)

print("\nAge AFTER handling invalid values:")
print(df["age"].tolist())


# ============================================================
# 8. CONVERT MARKS TO NUMERIC
# ============================================================

print("\n" + "=" * 70)
print("8. MARKS DATA TYPE CONVERSION")
print("=" * 70)

marks_columns = [
    "software_engineer",
    "toc",
    "computer_network",
    "machine_learning",
    "data_warehouse"
]

for column in marks_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

print("Marks after numeric conversion:")
print(df[marks_columns])


# ============================================================
# 9. HANDLE INVALID MARKS
# ============================================================

print("\n" + "=" * 70)
print("9. HANDLE INVALID MARKS")
print("=" * 70)

for column in marks_columns:

    invalid_mask = (
        df[column].notna()
        & ~df[column].between(0, 60)
    )

    invalid_values = df.loc[
        invalid_mask,
        column
    ].tolist()

    if len(invalid_values) > 0:
        print("\nInvalid values in", column, ":")
        print(invalid_values)

        df.loc[invalid_mask, column] = np.nan


print("\nMarks AFTER handling invalid values:")
print(df[marks_columns])


# ============================================================
# 10. HANDLE MISSING NUMERIC VALUES
# ============================================================

print("\n" + "=" * 70)
print("10. NUMERIC IMPUTATION")
print("=" * 70)

numeric_columns = [
    "age",
    "software_engineer",
    "toc",
    "computer_network",
    "machine_learning",
    "data_warehouse"
]

print("Missing values BEFORE imputation:")
print(df[numeric_columns].isna().sum())

for column in numeric_columns:

    median_value = float(df[column].median())

    df[column] = df[column].fillna(
        median_value
    )


print("\nMissing values AFTER imputation:")
print(df[numeric_columns].isna().sum())

print("\nDataset after numeric imputation:")
print(df)


# ============================================================
# 11. CLEAN RESULT
# ============================================================

print("\n" + "=" * 70)
print("11. RESULT STANDARDIZATION")
print("=" * 70)

print("Result BEFORE cleaning:")
print(df["result"].value_counts(dropna=False))


def clean_result(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value == "pass":
        return "Pass"

    if value == "fail":
        return "Fail"

    return np.nan


df["result"] = df["result"].map(clean_result)

# Fill missing result with mode
result_mode = str(df["result"].mode().iloc[0])

df["result"] = df["result"].fillna(result_mode)

print("\nResult mode used:", result_mode)

print("\nResult AFTER cleaning:")
print(df["result"].value_counts(dropna=False))

print("\nDataset after result cleaning:")
print(df)


# ============================================================
# 12. CLEAN GRADE
# ============================================================

print("\n" + "=" * 70)
print("12. GRADE STANDARDIZATION")
print("=" * 70)

print("Grade BEFORE cleaning:")
print(df["grade"].value_counts(dropna=False))


def clean_grade(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().upper()

    # Correct inconsistent grade representation
    if value == "1":
        return "F"

    valid_grades = {
        "A+",
        "A",
        "B",
        "C",
        "P",
        "O",
        "F"
    }

    if value in valid_grades:
        return value

    return np.nan


df["grade"] = df["grade"].map(clean_grade)

# Fill missing grade with mode
grade_mode = str(df["grade"].mode().iloc[0])

df["grade"] = df["grade"].fillna(grade_mode)

print("\nGrade mode used:", grade_mode)

print("\nGrade AFTER cleaning:")
print(df["grade"].value_counts(dropna=False))

print("\nDataset after grade cleaning:")
print(df)


# ============================================================
# 13. HANDLE MISSING ROLL NUMBER
# ============================================================

print("\n" + "=" * 70)
print("13. HANDLE MISSING ROLL NUMBER")
print("=" * 70)

print(
    "Missing Roll Numbers BEFORE:",
    int(df["roll_no"].isna().sum())
)

# Roll number is an identifier.
# Missing roll-number rows are removed.
df = df.dropna(
    subset=["roll_no"]
).reset_index(drop=True)

print(
    "Missing Roll Numbers AFTER:",
    int(df["roll_no"].isna().sum())
)

print("\nDataset after Roll Number cleaning:")
print(df)


# ============================================================
# 14. LABEL ENCODING
# ============================================================

print("\n" + "=" * 70)
print("14. LABEL ENCODING")
print("=" * 70)


# -------------------------
# Gender Encoding
# -------------------------

gender_encoder = LabelEncoder()

gender_values = np.asarray(
    df["gender"].astype(str).tolist(),
    dtype=str
)

gender_encoded = gender_encoder.fit_transform(
    gender_values
)

df["gender_encoded"] = np.asarray(
    gender_encoded,
    dtype=np.int64
)

print("Gender Encoding:")

for number, category in enumerate(
    gender_encoder.classes_
):
    print(category, "=", number)


# -------------------------
# Result Encoding
# -------------------------

result_encoder = LabelEncoder()

result_values = np.asarray(
    df["result"].astype(str).tolist(),
    dtype=str
)

result_encoded = result_encoder.fit_transform(
    result_values
)

df["result_encoded"] = np.asarray(
    result_encoded,
    dtype=np.int64
)

print("\nResult Encoding:")

for number, category in enumerate(
    result_encoder.classes_
):
    print(category, "=", number)


print("\nDataset after Label Encoding:")
print(df)


# ============================================================
# 15. FEATURE SCALING
# ============================================================

print("\n" + "=" * 70)
print("15. FEATURE SCALING USING STANDARD SCALER")
print("=" * 70)

numeric_features = [
    "age",
    "software_engineer",
    "toc",
    "computer_network",
    "machine_learning",
    "data_warehouse"
]

# Convert to a plain NumPy float array
X = np.asarray(
    df[numeric_features].to_numpy(),
    dtype=np.float64
)

scaler = StandardScaler()

# Scale the data
X_scaled = scaler.fit_transform(X)

# Convert result explicitly to NumPy float array
X_scaled = np.asarray(
    X_scaled,
    dtype=np.float64
)

# Create DataFrame
df_scaled = pd.DataFrame(
    X_scaled,
    columns=numeric_features,
    index=df.index
)

print("Original numerical features:")
print(df[numeric_features])

print("\nScaled numerical features:")
print(df_scaled)


# ============================================================
# 16. FINAL PREPROCESSED DATASET
# ============================================================

print("\n" + "=" * 70)
print("16. FINAL PREPROCESSED DATASET")
print("=" * 70)

print(df)

print("\nFinal Shape:")
print(df.shape)

print("\nFinal Missing Values:")
print(df.isna().sum())


# ============================================================
# 17. FINAL SCALED DATASET
# ============================================================

print("\n" + "=" * 70)
print("17. FINAL SCALED FEATURES")
print("=" * 70)

print(df_scaled)


# ============================================================
# 18. SAVE PREPROCESSED DATASET
# ============================================================

df.to_csv(
    "preprocessed_ML_dataset.csv",
    index=False
)


# ============================================================
# 19. SAVE SCALED DATASET
# ============================================================

scaled_output = df.copy()

for column in numeric_features:
    scaled_output[column] = df_scaled[column].to_numpy(
        dtype=np.float64
    )

scaled_output.to_csv(
    "scaled_ML_dataset.csv",
    index=False
)


# ============================================================
# 20. FINAL CHECK
# ============================================================

print("\n" + "=" * 70)
print("FINAL CHECK")
print("=" * 70)

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nAny missing values:")
print(df.isna().any().any())

print("\nFiles created:")
print("1. preprocessed_ML_dataset.csv")
print("2. scaled_ML_dataset.csv")

print("\n" + "=" * 70)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)
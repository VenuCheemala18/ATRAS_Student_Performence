

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(ROOT / "data" / "student_data.csv")

print("Original dataset:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing numerical values
numeric_columns = df.select_dtypes(
    include="number"
).columns

df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)

# Fill missing categorical values
df["exam_readiness"] = df["exam_readiness"].fillna(
    df["exam_readiness"].mode()[0]
)

# Correct invalid ranges
df["attendance"] = df["attendance"].clip(0, 100)
df["study_hours"] = df["study_hours"].clip(0, 24)

for column in [
    "assignment_score",
    "quiz_score",
    "mock_test_score",
    "exam_score"
]:
    df[column] = df[column].clip(0, 100)

# Save cleaned dataset
df.to_csv(
    ROOT / "data" / "cleaned_data.csv",
    index=False
)

print("\nData preprocessing completed!")
print("Cleaned dataset:", df.shape)
print("Saved cleaned_data.csv")

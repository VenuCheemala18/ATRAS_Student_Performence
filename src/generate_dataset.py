
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

# Generate 1000 student records
n = 1000

data = pd.DataFrame({
    "student_id": range(1, n + 1),
    "attendance": np.random.randint(40, 101, n),
    "study_hours": np.round(
        np.random.uniform(1, 8, n), 1
    ),
    "assignment_score": np.random.randint(30, 101, n),
    "quiz_score": np.random.randint(25, 101, n),
    "mock_test_score": np.random.randint(20, 101, n)
})

# Generate simulated examination scores
exam_score = (
    0.20 * data["attendance"]
    + 0.15 * data["study_hours"] * 10
    + 0.20 * data["assignment_score"]
    + 0.20 * data["quiz_score"]
    + 0.25 * data["mock_test_score"]
    + np.random.normal(0, 7, n)
)

data["exam_score"] = np.clip(
    exam_score, 0, 100
).round(2)

# Create target column
data["exam_readiness"] = np.where(
    data["exam_score"] >= 60,
    "Ready",
    "Not Ready"
)

# Save dataset
ROOT = Path(__file__).resolve().parents[1]
data_folder = ROOT / "data"
data_folder.mkdir(exist_ok=True)

data.to_csv(data_folder / "student_data.csv", index=False)

print("Dataset generated successfully!")
print(data.head())
print("\nDataset Shape:", data.shape)
print("\nReadiness Distribution:")
print(data["exam_readiness"].value_counts())


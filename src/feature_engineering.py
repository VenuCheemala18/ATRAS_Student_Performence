
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "cleaned_data.csv")

# Average internal score
df["average_internal_score"] = (
    df["assignment_score"]
    + df["quiz_score"]
    + df["mock_test_score"]
) / 3

# Study category
df["study_category"] = pd.cut(
    df["study_hours"],
    bins=[0, 2, 5, 24],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

# Attendance category
df["attendance_category"] = pd.cut(
    df["attendance"],
    bins=[0, 60, 80, 100],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

# Statistical analysis
print("Mean exam score:", df["exam_score"].mean())
print("Median exam score:", df["exam_score"].median())
print("Standard deviation:", df["exam_score"].std())

print("\nCorrelation Analysis:")
print(df.select_dtypes(include="number").corr())

# Save engineered data
df.to_csv(
    ROOT / "data" / "cleaned_data.csv",
    index=False
)

print("\nFeature engineering completed!")

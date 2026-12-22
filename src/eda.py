
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "cleaned_data.csv")

# Statistical summary
print("\nStatistical Analysis:")
print(df.describe())

print("\nReadiness Distribution:")
print(df["exam_readiness"].value_counts())

# Create visualization folder
plot_folder = ROOT / "reports" / "plots"
plot_folder.mkdir(parents=True, exist_ok=True)

# 1. Readiness distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="exam_readiness")
plt.title("Student Exam Readiness")
plt.savefig(plot_folder / "readiness_distribution.png")
plt.show()

# 2. Attendance vs examination score
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="attendance",
    y="exam_score",
    hue="exam_readiness"
)
plt.title("Attendance vs Exam Score")
plt.savefig(plot_folder / "attendance_vs_exam.png")
plt.show()

# 3. Correlation heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation")
plt.savefig(plot_folder / "correlation_heatmap.png")
plt.show()

# 4. Study hours distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["study_hours"], kde=True)
plt.title("Study Hours Distribution")
plt.savefig(plot_folder / "study_hours.png")
plt.show()

print("\nEDA completed successfully!")

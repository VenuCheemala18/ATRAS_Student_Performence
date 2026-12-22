
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

# Load trained model
model = joblib.load(
    ROOT / "models" / "best_model.pkl"
)

# Load test predictions
df = pd.read_csv(
    ROOT / "reports" / "test_predictions.csv"
)

y_true = df["actual"]
y_pred = df["predicted"]

# Classification report
report = classification_report(
    y_true,
    y_pred,
    zero_division=0
)

# Confusion matrix
matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=["Not Ready", "Ready"]
)

# Model comparison
comparison = pd.read_csv(
    ROOT / "reports" / "model_comparison.csv"
)

print("MODEL COMPARISON")
print(comparison)

print("\nCLASSIFICATION REPORT")
print(report)

print("\nCONFUSION MATRIX")
print(matrix)

# Save evaluation report
report_path = ROOT / "reports" / "model_evaluation.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("ATRAS MODEL EVALUATION REPORT\n")
    file.write("=" * 40 + "\n\n")

    file.write("MODEL COMPARISON\n")
    file.write(comparison.to_string(index=False))

    file.write("\n\nCLASSIFICATION REPORT\n")
    file.write(report)

    file.write("\n\nCONFUSION MATRIX\n")
    file.write(str(matrix))

print("\nEvaluation report saved successfully!")

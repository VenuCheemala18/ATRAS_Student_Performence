
import pandas as pd
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load trained model
model = joblib.load(
    ROOT / "models" / "best_model.pkl"
)

# Get student information
attendance = float(input("Enter attendance (%): "))
study_hours = float(input("Enter daily study hours: "))
assignment = float(input("Enter assignment score: "))
quiz = float(input("Enter quiz score: "))
mock_test = float(input("Enter mock test score: "))

# Calculate average score
average = (
    assignment + quiz + mock_test
) / 3

# Create input DataFrame
student = pd.DataFrame([{
    "attendance": attendance,
    "study_hours": study_hours,
    "assignment_score": assignment,
    "quiz_score": quiz,
    "mock_test_score": mock_test,
    "average_internal_score": average
}])

# Predict
prediction = model.predict(student)[0]

probabilities = model.predict_proba(student)[0]

print("\n-----------------------------")
print("STUDENT READINESS RESULT")
print("-----------------------------")

print("Prediction:", prediction)

for label, probability in zip(
    model.classes_, probabilities
):
    print(f"{label}: {probability:.2%}")

if prediction == "Not Ready":
    print("\nRecommendation: Improve preparation and practice.")
else:
    print("\nRecommendation: Continue the current study plan.")


import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(ROOT / "data" / "cleaned_data.csv")

# Select input features
FEATURES = [
    "attendance",
    "study_hours",
    "assignment_score",
    "quiz_score",
    "mock_test_score",
    "average_internal_score"
]

X = df[FEATURES]
y = df["exam_readiness"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42
    )
}

results = []

best_model = None
best_model_name = None
best_f1 = -1

# Train models
for name, algorithm in models.items():

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="Ready",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="Ready",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="Ready",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

# Save model comparison
results_df = pd.DataFrame(results)

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)

results_df.to_csv(
    ROOT / "reports" / "model_comparison.csv",
    index=False
)

# Save best model
joblib.dump(
    best_model,
    ROOT / "models" / "best_model.pkl"
)

# Save scaler separately for inspection/reuse
joblib.dump(
    best_model.named_steps["scaler"],
    ROOT / "models" / "scaler.pkl"
)

# Save test records for evaluation report
test_results = X_test.copy()
test_results["actual"] = y_test.values
test_results["predicted"] = best_model.predict(X_test)

test_results.to_csv(
    ROOT / "reports" / "test_predictions.csv",
    index=False
)

print("\n------------------------------")
print("Best Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))
print("Model saved successfully!")
print("------------------------------")

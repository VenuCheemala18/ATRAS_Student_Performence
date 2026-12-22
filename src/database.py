
import sqlite3
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load student data
df = pd.read_csv(
    ROOT / "data" / "cleaned_data.csv"
)

# Connect to SQLite
connection = sqlite3.connect(
    ROOT / "data" / "atras_students.db"
)

# Create students table
df.to_sql(
    "students",
    connection,
    if_exists="replace",
    index=False
)

# SQL Query 1: Total students
query1 = """
SELECT COUNT(*) AS total_students
FROM students;
"""

# SQL Query 2: Readiness distribution
query2 = """
SELECT exam_readiness,
       COUNT(*) AS total_students
FROM students
GROUP BY exam_readiness;
"""

# SQL Query 3: Low attendance students
query3 = """
SELECT student_id, attendance
FROM students
WHERE attendance < 60;
"""

# SQL Query 4: Average examination score
query4 = """
SELECT AVG(exam_score) AS average_score
FROM students;
"""

# SQL Query 5: Top 10 students
query5 = """
SELECT student_id, exam_score
FROM students
ORDER BY exam_score DESC
LIMIT 10;
"""

queries = {
    "Total Students": query1,
    "Readiness Distribution": query2,
    "Low Attendance": query3,
    "Average Exam Score": query4,
    "Top 10 Students": query5
}

for title, query in queries.items():

    print("\n", title)
    print("-" * 40)

    result = pd.read_sql_query(
        query,
        connection
    )

    print(result)

connection.close()

print("\nSQLite database created successfully!")

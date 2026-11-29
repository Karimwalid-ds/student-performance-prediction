# Adds the Grade column (A/B/C/D) to the original Kaggle file and saves it as data.csv.
# Download student_habits_performance.csv from Kaggle and place it next to this script.
import pandas as pd
df = pd.read_csv("student_habits_performance.csv")

df["Grade"] = df["exam_score"].apply(
    lambda x: "A" if x >= 90
    else "B" if x >= 80
    else "C" if x >= 70
    else "D"
)

df.to_csv("data.csv", index=False)
print(df.head())
print(df.shape)
print(df.columns)

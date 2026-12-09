import pandas as pd

df = pd.read_csv("student-scores.csv")
subject_cols = [
    "math_score", "history_score", "physics_score",
    "chemistry_score", "biology_score", "english_score", "geography_score",
]
df["overall_average"] = df[subject_cols].mean(axis=1)

performance_tag = []
for index, row in df.iterrows():
    avg = row["overall_average"]
    absence = row["absence_days"]
    if avg > 85 and absence < 3:
        performance_tag.append("Excellent")
    elif avg < 70 or absence > 5:
        performance_tag.append("Needs Improvement")
    elif 70 <= avg <= 85:
        performance_tag.append("Good")
    else:
        performance_tag.append("Good")  

df["performance_tag"] = performance_tag

print(df[["first_name", "last_name", "overall_average", "absence_days", "performance_tag"]].head(10).to_string(index=False))
print("\nCounts per performance tag:")
print(df["performance_tag"].value_counts())
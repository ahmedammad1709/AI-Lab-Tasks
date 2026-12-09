import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

reviews = [
    "This phone is fantastic, the camera is sharp and the battery lasts all day.",
    "I absolutely loved the movie, the acting was brilliant and the story was moving.",
    "The staff were friendly and the food arrived hot and delicious.",
    "Excellent value for money, I would happily buy it again.",
    "I expected to hate this book, but it turned out to be wonderful.",
    "The laptop stopped working after two days, a complete waste of money.",
    "Terrible service, we waited an hour and the food was cold.",
    "The movie was boring and far too long, I almost fell asleep.",
    "Very disappointing quality, the product broke in a week.",
    "Great idea, but the execution was awful and the story was a mess.",
]
true_labels = ["POSITIVE"] * 5 + ["NEGATIVE"] * 5

classifier = pipeline("sentiment-analysis")
results = classifier(reviews)

df = pd.DataFrame({
    "Review": reviews,
    "Predicted": [r["label"] for r in results],
    "Score": [round(r["score"], 4) for r in results],
})
pd.set_option("display.max_colwidth", 90)
display(df)

df["True"] = true_labels
df["Correct"] = df["Predicted"] == df["True"]

accuracy = df["Correct"].mean()
print(f"Correct predictions: {df['Correct'].sum()} / {len(df)}")
print(f"Accuracy           : {accuracy * 100:.1f}%")
print()

wrong = df[~df["Correct"]]
if len(wrong) == 0:
    print("No review was misclassified.")
else:
    print("Misclassified reviews:")
    display(wrong[["Review", "True", "Predicted", "Score"]])

display(df)

edge_cases = [
    "Oh great, another meeting that could have been an email. Just what I needed.",
    "The package arrived on Tuesday and the box was brown.",
]
edge_results = classifier(edge_cases)

for text, r in zip(edge_cases, edge_results):
    print(f"Text      : {text}")
    print(f"Prediction: {r['label']}  (score {r['score']:.4f})")
    print()

classifier2 = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")
results2 = classifier2(reviews)


def stars_to_label(label):
    stars = int(label.split()[0])
    if stars <= 2:
        return "NEGATIVE"
    if stars >= 4:
        return "POSITIVE"
    return "NEUTRAL"


df["Model2_Stars"] = [r["label"] for r in results2]
df["Model2_Predicted"] = [stars_to_label(r["label"]) for r in results2]
df["Model2_Score"] = [round(r["score"], 4) for r in results2]
df["Model2_Correct"] = df["Model2_Predicted"] == df["True"]

display(df[["Review", "True", "Predicted", "Model2_Stars", "Model2_Predicted", "Model2_Score"]])

acc1 = df["Correct"].mean()
acc2 = df["Model2_Correct"].mean()
print(f"Model 1 (default distilbert)    accuracy: {acc1 * 100:.1f}%")
print(f"Model 2 (nlptown bert 5-star)   accuracy: {acc2 * 100:.1f}%")

print()
for text, r in zip(edge_cases, classifier2(edge_cases)):
    print(f"Text      : {text}")
    print(f"Model 2   : {r['label']}  -> {stars_to_label(r['label'])}  (score {r['score']:.4f})")
    print()

categories = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
counts1 = df["Predicted"].value_counts().reindex(categories, fill_value=0)
counts2 = df["Model2_Predicted"].value_counts().reindex(categories, fill_value=0)

x = range(len(categories))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar([i - width / 2 for i in x], counts1.values, width, label="Model 1 (default)", color="steelblue")
plt.bar([i + width / 2 for i in x], counts2.values, width, label="Model 2 (nlptown)", color="orange")
plt.xticks(list(x), categories)
plt.ylabel("Number of reviews")
plt.title("Predicted sentiment counts (10 reviews: 5 positive, 5 negative)")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.show()

print("Model 1:", dict(counts1))
print("Model 2:", dict(counts2))

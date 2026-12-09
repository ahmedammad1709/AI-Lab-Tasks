import time
import pandas as pd
from transformers import pipeline

sentences_en = [
    "Good morning, how are you today?",
    "I go to university by bus every day.",
    "Artificial intelligence is changing the world.",
    "My laptop needs a new battery.",
    "Technology makes learning easier for everyone.",
]

translators = {
    "French": pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr"),
    "Urdu": pipeline("translation", model="Helsinki-NLP/opus-mt-en-ur"),
    "German": pipeline("translation", model="Helsinki-NLP/opus-mt-en-de"),
}

translations = {}
times = {}

for lang, translator in translators.items():
    translator("Hello")
    start = time.time()
    out = translator(sentences_en, max_length=100)
    times[lang] = time.time() - start
    translations[lang] = [o["translation_text"] for o in out]

table = pd.DataFrame({"English": sentences_en, **translations})
pd.set_option("display.max_colwidth", 70)
display(table)

back_translator = pipeline("translation", model="Helsinki-NLP/opus-mt-fr-en")
back = back_translator(translations["French"], max_length=100)

round_trip = pd.DataFrame({
    "Original (English)": sentences_en,
    "French": translations["French"],
    "Back to English": [b["translation_text"] for b in back],
})
display(round_trip)

long_sentence = ("Artificial intelligence and machine learning are changing the way people work, study and communicate "
                 "with each other all around the world every single day.")

french = translators["French"]
short_out = french(long_sentence, max_length=10)[0]["translation_text"]
long_out = french(long_sentence, max_length=100)[0]["translation_text"]

print("Original      :", long_sentence)
print()
print("max_length=10 :", short_out)
print("max_length=100:", long_out)
print()
print("Words in max_length=10 output :", len(short_out.split()))
print("Words in max_length=100 output:", len(long_out.split()))

import matplotlib.pyplot as plt

time_df = pd.DataFrame({
    "Language": list(times.keys()),
    "Time for 5 sentences (s)": [round(t, 3) for t in times.values()],
    "Time per sentence (s)": [round(t / len(sentences_en), 3) for t in times.values()],
})
display(time_df)

plt.figure(figsize=(7, 4))
plt.bar(time_df["Language"], time_df["Time for 5 sentences (s)"], color=["steelblue", "orange", "green"])
plt.ylabel("Seconds")
plt.title("Translation time for 5 sentences")
plt.grid(axis="y", alpha=0.3)
plt.show()

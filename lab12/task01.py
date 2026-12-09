import string
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer

paragraph = ("Natural Language Processing is a branch of Artificial Intelligence that helps computers understand human language. "
             "It is used in chatbots, translation, sentiment analysis and search engines. "
             "Modern NLP models learn useful patterns from huge amounts of text data. "
             "Tokenization and stopword removal are important steps that clean raw text before a model uses it. "
             "Good preprocessing makes language models faster and more accurate.")

sentences = sent_tokenize(paragraph)
tokens = word_tokenize(paragraph)

print("Total sentences:", len(sentences))
print("Total tokens   :", len(tokens))
print()
for i, s in enumerate(sentences, 1):
    print(f"Sentence {i}: {s}")
print()
print("Tokens:", tokens)

lower_tokens = [t.lower() for t in tokens]
no_punct = [t for t in lower_tokens if t not in string.punctuation]

stop_words = set(stopwords.words("english"))
cleaned = [t for t in no_punct if t not in stop_words]

print("Tokens after lowercase + punctuation removal:", len(no_punct))
print("Stopword tokens removed                     :", len(no_punct) - len(cleaned))
print("Tokens left after cleaning                  :", len(cleaned))
print()
print("Removed stopwords:", [t for t in no_punct if t in stop_words])
print("Cleaned tokens   :", cleaned)

tagged = nltk.pos_tag(cleaned)
print("POS tags:", tagged)

nouns = [w for w, tag in tagged if tag.startswith("NN")]
verbs = [w for w, tag in tagged if tag.startswith("VB")]
adjectives = [w for w, tag in tagged if tag.startswith("JJ")]

print()
print("Nouns      :", len(nouns), nouns)
print("Verbs      :", len(verbs), verbs)
print("Adjectives :", len(adjectives), adjectives)

vectorizer = CountVectorizer()
bow = vectorizer.fit_transform(sentences)

print("Vocabulary size:", len(vectorizer.get_feature_names_out()))
print("Vocabulary:", list(vectorizer.get_feature_names_out()))

bow_df = pd.DataFrame(
    bow.toarray(),
    columns=vectorizer.get_feature_names_out(),
    index=[f"Sentence {i}" for i in range(1, len(sentences) + 1)]
)
display(bow_df)

word_counts = Counter(cleaned)
top10 = word_counts.most_common(10)
print("Top 10 words:", top10)

words = [w for w, c in top10]
counts = [c for w, c in top10]

plt.figure(figsize=(10, 5))
plt.bar(words, counts, color="steelblue")
plt.xlabel("Word")
plt.ylabel("Frequency")
plt.title("Top 10 Most Frequent Words")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

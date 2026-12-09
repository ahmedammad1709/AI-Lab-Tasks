import pandas as pd
from transformers import pipeline
from IPython.display import HTML, display

context = ("Artificial Intelligence is the ability of machines to perform tasks that normally require human intelligence. "
           "The term was first introduced by John McCarthy in 1956 at the Dartmouth Conference. "
           "Machine learning is a subset of AI that allows computers to learn from data without being explicitly programmed. "
           "Deep learning uses neural networks with many layers and is widely used for image recognition and language understanding. "
           "Today, AI powers voice assistants such as Siri and Alexa, recommends movies on Netflix, and helps doctors detect diseases from medical scans. "
           "Self-driving cars use AI to understand roads and avoid obstacles. "
           "Companies and governments around the world are investing billions of dollars every year to develop new AI tools. "
           "Many experts believe that AI will transform healthcare, education and transportation in the coming decades. "
           "However, it also raises concerns about privacy, job losses and fairness, so researchers are working on making AI safe and ethical.")

print("Passage length:", len(context.split()), "words")

questions = [
    "Who introduced the term Artificial Intelligence?",
    "In which year was the term introduced?",
    "What is machine learning?",
    "What is deep learning widely used for?",
    "Which service recommends movies using AI?",
    "What do self-driving cars use AI for?",
    "What concerns does AI raise?",
]

unanswerable = [
    "Who won the FIFA World Cup in 2022?",
    "What is the capital city of France?",
]

qa = pipeline("question-answering")

rows = []
for q in questions:
    out = qa(question=q, context=context)
    rows.append({
        "Question": q,
        "Answer": out["answer"],
        "Score": round(out["score"], 4),
        "Start": out["start"],
        "End": out["end"],
    })

qa_df = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 80)
display(qa_df)

threshold = 0.3

all_questions = questions + unanswerable
rows = []
for q in all_questions:
    out = qa(question=q, context=context)
    final_answer = out["answer"] if out["score"] >= threshold else "Answer not found"
    rows.append({
        "Question": q,
        "Model answer": out["answer"],
        "Score": round(out["score"], 4),
        "Final answer (threshold 0.3)": final_answer,
        "Start": out["start"],
        "End": out["end"],
    })

final_df = pd.DataFrame(rows)
display(final_df)

for q in all_questions:
    out = qa(question=q, context=context)
    print(f"Question: {q}")
    if out["score"] >= threshold:
        print(f"Answer  : {out['answer']}   (score {out['score']:.4f}, start={out['start']}, end={out['end']})")
        highlighted = (context[:out["start"]]
                       + "<mark style='background-color:#ffe066'><b>" + context[out["start"]:out["end"]] + "</b></mark>"
                       + context[out["end"]:])
        display(HTML("<p style='font-size:14px; line-height:1.6'>" + highlighted + "</p>"))
    else:
        print(f"Answer not found   (score {out['score']:.4f}, below threshold {threshold})")
    print("-" * 80)

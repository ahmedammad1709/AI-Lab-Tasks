import pandas as pd
from transformers import pipeline

article = """Solar energy is one of the fastest growing sources of renewable power in the world. It works by capturing sunlight with panels made of photovoltaic cells, which turn light directly into electricity. Unlike coal, oil and natural gas, sunlight is free, available almost everywhere and does not run out. Because solar panels produce no smoke or harmful gases while they generate power, they help to reduce air pollution and slow down climate change.

Over the last decade the cost of solar panels has fallen by more than eighty percent. This drop in price has made solar power cheaper than fossil fuels in many countries, and governments and businesses have started to invest heavily in large solar farms. Families are also installing small panels on their roofs, which lowers their electricity bills and can even allow them to sell extra power back to the national grid. Some cities now require new buildings to include solar panels, and schools and hospitals are using them to save money.

However, solar energy has some limits. Panels only produce electricity when the sun is shining, so output drops at night and on cloudy days. To solve this problem, engineers are developing better batteries that can store energy during the day and release it in the evening. Building solar farms also needs a lot of land, and the production and recycling of panels must be managed carefully to avoid waste.

Many experts believe that solar energy will play a major role in the future energy system. Countries with plenty of sunshine, including Pakistan, have a great opportunity to reduce their dependence on imported fuel and to bring electricity to remote villages that are not connected to the main grid. With continued research, falling costs and supportive policies, solar power could supply a large share of the world's electricity within the next few decades, creating jobs and cleaner air for everyone."""

original_words = len(article.split())
print("Article length:", original_words, "words")

summarizer = pipeline("summarization")

settings = [(30, 10), (60, 30), (120, 50)]
rows = []
for max_len, min_len in settings:
    summary = summarizer(article, max_length=max_len, min_length=min_len, do_sample=False)[0]["summary_text"]
    summary_words = len(summary.split())
    rows.append({
        "max_length / min_length": f"{max_len} / {min_len}",
        "Summary": summary,
        "Summary words": summary_words,
        "Compression ratio": round(summary_words / original_words, 3),
    })

summary_df = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 200)
display(summary_df)

for r in rows:
    print(f"[{r['max_length / min_length']}] ({r['Summary words']} words, ratio {r['Compression ratio']}):")
    print(r["Summary"])
    print()

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

chat_tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
chat_model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")
print("DialoGPT-small loaded.")

chat_history_ids = None
transcript = []

print("Chatbot ready. Type 'quit' to stop.\n")

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "quit":
        print("Bot: Goodbye!")
        break

    new_ids = chat_tokenizer.encode(user_input + chat_tokenizer.eos_token, return_tensors="pt")

    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_ids], dim=-1)
    else:
        bot_input_ids = new_ids

    if bot_input_ids.shape[-1] > 800:
        bot_input_ids = bot_input_ids[:, -800:]

    chat_history_ids = chat_model.generate(
        bot_input_ids,
        attention_mask=torch.ones_like(bot_input_ids),
        max_new_tokens=60,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.8,
        pad_token_id=chat_tokenizer.eos_token_id,
    )

    reply = chat_tokenizer.decode(chat_history_ids[0, bot_input_ids.shape[-1]:], skip_special_tokens=True)
    print("Bot:", reply)
    transcript.append((user_input, reply))

print("\n----- Transcript -----")
for i, (u, b) in enumerate(transcript, 1):
    print(f"Turn {i}")
    print("  You:", u)
    print("  Bot:", b)

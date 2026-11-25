import time
from main import retriever, answer_chain, format_docs

# (question, keyword that must appear, or None if the answer is not in the paper)
TESTS = [
    ("How many attention heads does the base model use?", "8"),
    ("What BLEU score did the big Transformer get on English-to-German?", "28.4"),
    ("What optimizer did the authors use?", "adam"),
    ("How many warmup steps were used for the learning rate?", "4000"),
    ("What is the model dimension d_model of the base model?", "512"),
    ("How many layers does the encoder have?", "6"),
    ("What is the inner-layer dimension of the feed-forward network?", "2048"),
    ("What value of label smoothing was used?", "0.1"),
    ("What type of positional encoding is used?", "sine"),
    ("How many GPUs were used for training?", "8"),
    ("What is multi-head attention?", "parallel"),
    ("What is the capital of France?", None),
    ("Who is the CEO of OpenAI?", None),
    ("How many parameters does GPT-4 have?", None),
]

def ask(q):
    for _ in range(3):
        try:
            docs = retriever.invoke(q)
            ans = answer_chain.invoke({"context": format_docs(docs), "history": [], "question": q})
            return docs, ans
        except Exception as e:
            print("  error, retrying:", str(e)[:80])
            time.sleep(20)
    return [], ""

retrieval_ok = answer_ok = answerable = 0

for q, keyword in TESTS:
    docs, ans = ask(q)
    text = format_docs(docs).lower()
    a = ans.lower()

    if keyword is None:
        ok = "don't know" in a or "do not know" in a
        print(f"{'PASS' if ok else 'FAIL'} [no-answer] {q}")
        answer_ok += ok
    else:
        answerable += 1
        r = keyword.lower() in text
        a_ok = keyword.lower() in a
        retrieval_ok += r
        answer_ok += a_ok
        print(f"retrieval={'Y' if r else 'N'} answer={'Y' if a_ok else 'N'}  {q}")
    time.sleep(5)  # avoid rate limits

print(f"\nRetrieval: {retrieval_ok}/{answerable}")
print(f"Answers:   {answer_ok}/{len(TESTS)}")
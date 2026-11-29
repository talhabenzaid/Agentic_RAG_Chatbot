import time
from advance_graph import ask_final
from main import format_docs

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
    # comparison (needs 2 searches)
    ("Compare the BLEU score of the base and big model on English-to-German", ["27.3", "28.4"]),
    ("Compare the BLEU of the big model on English-to-German and English-to-French", ["28.4", "41"]),
    # multi-part
    ("What optimizer was used and what were its beta1 and beta2 values?", ["adam", "0.98"]),
    ("How many layers and how many heads does the base model have?", ["6", "8"]),
    # small talk (must NOT say "I don't know")
    ("hi", "SMALLTALK"),
    # looks related but not in the paper
    ("Who invented the Transformer at OpenAI?", None),
]

def ask(q):
    for _ in range(3):
        try:
            result = ask_final(q)
            return result["docs"], result["answer"]
        except Exception as e:
            print("  error, retrying:", str(e)[:80])
            time.sleep(30)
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
    elif keyword == "SMALLTALK":
        ok = "don't know" not in a and len(a) > 0
        print(f"{'PASS' if ok else 'FAIL'} [small-talk] {q}")
        answer_ok += ok
    else:
        keywords = keyword if isinstance(keyword, list) else [keyword]
        answerable += 1
        r = all(k.lower() in text for k in keywords)
        a_ok = all(k.lower() in a for k in keywords)
        retrieval_ok += r
        answer_ok += a_ok
        print(f"retrieval={'Y' if r else 'N'} answer={'Y' if a_ok else 'N'}  {q}")
    time.sleep(8)

print(f"\nRetrieval: {retrieval_ok}/{answerable}")
print(f"Answers:   {answer_ok}/{len(TESTS)}")
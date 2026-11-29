import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from main import llm
from advance_graph import ask_final

# (question, reference answer, or None if not in the documents)
TESTS = [
    ("How many attention heads does the base model use?", "8 heads"),
    ("What optimizer did the authors use?", "Adam optimizer"),
    ("Compare the BLEU score of the base and big model on English-to-German", "base 27.3, big 28.4"),
    ("What optimizer was used and what were its beta values?", "Adam with beta1 0.9 and beta2 0.98"),
    ("How many layers and heads does the base model have?", "6 layers, 8 heads"),
    ("What is multi-head attention?", "Several attention layers run in parallel on different learned projections, then concatenated and projected"),
    ("hi", "SMALLTALK"),
    ("What is the capital of France?", None),
    ("Who invented the Transformer at OpenAI?", None),
]

judge_chain = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader. Compare the bot answer to the reference answer.\n"
     "- If the reference is NONE, the bot must refuse (say it does not know). Reply CORRECT only if it refused.\n"
     "- If the reference is SMALLTALK, the bot must reply politely without refusing.\n"
     "- Otherwise reply CORRECT only if the bot answer contains the same key facts and numbers.\n"
     "Reply with one word: CORRECT or WRONG."),
    ("human", "Question: {q}\nReference: {ref}\nBot answer: {ans}"),
]) | llm | StrOutputParser()

def run(fn, retries=3):
    for _ in range(retries):
        try:
            return fn()
        except Exception as e:
            print("  error, retrying:", str(e)[:80])
            time.sleep(30)
    return None

score = 0
for q, ref in TESTS:
    result = run(lambda: ask_final(q))
    ans = result["answer"] if result else ""
    time.sleep(5)
    verdict = run(lambda: judge_chain.invoke({"q": q, "ref": ref or "NONE", "ans": ans})) or "WRONG"
    ok = verdict.strip().upper().startswith("CORRECT")
    score += ok
    print(f"{'PASS' if ok else 'FAIL'}  {q}")
    if not ok:
        print(f"      bot said: {ans[:150]}")
    time.sleep(8)

print(f"\nJudge score: {score}/{len(TESTS)}")
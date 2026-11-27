from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from main import retriever, llm, answer_chain, format_docs
import os


# STATE: the shared data passed between nodes
class State(TypedDict):
    question: str
    query: str      # current search query (changes when rewritten)
    docs: list
    answer: str
    good: bool      # did the grader accept the chunks?
    retries: int


# PROMPTS
grade_chain = ChatPromptTemplate.from_messages([
    ("system", "You grade search results. Reply only YES if the context contains the information needed to answer the question, otherwise NO."),
    ("human", "Question: {question}\n\nContext:\n{context}"),
]) | llm | StrOutputParser()

rewrite_chain = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question as a short search query about the SAME topic, using different keywords than the previous query. Never change the topic. Return only the query."),
    ("human", "Question: {question}\nPrevious query: {query}"),
]) | llm | StrOutputParser()


# NODES
def retrieve(state: State):
    docs = retriever.invoke(state["query"])
    return {"docs": docs}


def grade(state: State):
    verdict = grade_chain.invoke({
        "question": state["question"],
        "context": format_docs(state["docs"]),
    })
    return {"good": "YES" in verdict.upper() or not verdict.strip()}


def rewrite(state: State):
    new_query = rewrite_chain.invoke({
        "question": state["question"],
        "query": state["query"],
    })
    print(f" rewriting query: {new_query.strip()}")
    return {"query": new_query.strip(), "retries": state["retries"] + 1}


def answer(state: State):
    ans = answer_chain.invoke({
        "context": format_docs(state["docs"]),
        "history": [],
        "question": state["question"],
    })
    return {"answer": ans}


# CONDITIONAL EDGE: answer if good, or if retries are used up; otherwise rewrite
def route(state: State):
    if state["good"] or state["retries"] >= 2:
        return "answer"
    return "rewrite"


# BUILD THE GRAPH
builder = StateGraph(State)
builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade)
builder.add_node("rewrite", rewrite)
builder.add_node("answer", answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", route, {"answer": "answer", "rewrite": "rewrite"})
builder.add_edge("rewrite", "retrieve")
builder.add_edge("answer", END)

graph = builder.compile()


def ask_graph(q: str):
    return graph.invoke({"question": q, "query": q, "docs": [], "answer": "", "good": False, "retries": 0})


# CHAT LOOP
if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'exit'): ")
        if q.lower() == "exit":
            break
        try:
            result = ask_graph(q)
        except Exception as e:
            print(f"\nModel error, try again: {str(e)[:100]}")
            continue
        print("\n" + result["answer"])
        sources = sorted({f"{os.path.basename(d.metadata.get('source', '?'))} p.{d.metadata.get('page', 0) + 1}" for d in result["docs"]})
        print(f"\nSources: {sources}")
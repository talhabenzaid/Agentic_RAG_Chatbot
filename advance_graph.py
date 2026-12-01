import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from main import retriever, llm, answer_chain, format_docs
from graph import grade_chain, rewrite_chain
import sqlite3
import uuid
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, AIMessage

# STATE
class State(TypedDict):
    question: str
    history: list
    plan: list
    docs: list
    context: str
    answer: str


# PLANNER: one LLM call that does routing AND splitting
plan_chain = ChatPromptTemplate.from_messages([
    ("system",
     "You route questions for a chatbot that answers from documents.\n"
     "Use the chat history to make each query standalone (replace 'it', 'that', etc.).\n"
     "- If the message is a greeting, thanks, or small talk, reply with exactly: CHAT\n"
     "- Otherwise reply with 1 search query per line (max 2).\n"
     "  Use 1 line for a simple question, one line per part for comparisons.\n"
     "Never add queries about topics the user did not mention.\n"
     "Return only CHAT or the query lines, nothing else."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
]) | llm | StrOutputParser()

chat_chain = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly assistant for a document Q&A bot. Reply briefly and invite the user to ask about the documents."),
    ("human", "{question}"),
]) | llm | StrOutputParser()


# NODES
def plan(state: State):
    out = plan_chain.invoke({"question": state["question"], "history": state.get("history", [])}).strip()
    if out.upper().startswith("CHAT") or not out:
        return {"plan": []}
    queries = [l.strip("-*0123456789.) ").strip() for l in out.splitlines() if l.strip()]
    return {"plan": queries[:2] or [state["question"]]}


def chat(state: State):
    return {"answer": chat_chain.invoke({"question": state["question"]}), "docs": []}


def research(state: State):
    """For each sub-question: retrieve -> grade -> (rewrite -> retrieve) max 2 retries."""
    all_docs, parts = [], []
    for sub in state["plan"]:
        query = sub
        for attempt in range(2):                      # 1 search + up to 1 retries
            docs = retriever.invoke(query)
            verdict = grade_chain.invoke({"question": sub, "context": format_docs(docs)})
            good = "YES" in verdict.upper() or not verdict.strip()
            if good or attempt == 1:
                break
            query = rewrite_chain.invoke({"question": sub, "query": query}).strip()
            print(f"  rewriting: {query}")
        print(f"  searched: {sub}")
        all_docs.extend(docs)
        parts.append(f"### {sub}\n{format_docs(docs)}")

    seen, unique = set(), []                           # remove duplicate chunks    
    for d in all_docs:
        if d.page_content not in seen:
            seen.add(d.page_content)
            unique.append(d)
    return {"docs": unique, "context": "\n\n".join(parts)}


def answer(state: State):
    ans = answer_chain.invoke({
        "context": state["context"],
        "history": state.get("history", []),
        "question": state["question"],
    })
    return {"answer": ans}

def remember(state: State):
    history = state.get("history", []) + [HumanMessage(state["question"]), AIMessage(state["answer"])]
    return {"history": history[-8:]}   # keep the last 4 exchanges


# ROUTE
def route(state: State):
    return "research" if state["plan"] else "chat"


# BUILD
builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("chat", chat)
builder.add_node("research", research)
builder.add_node("answer", answer)
builder.add_node("remember", remember)

builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", route, {"research": "research", "chat": "chat"})
builder.add_edge("research", "answer")
builder.add_edge("answer", "remember")
builder.add_edge("chat", "remember")
builder.add_edge("remember", END)

conn = sqlite3.connect("memory.db", check_same_thread=False)
final_graph = builder.compile(checkpointer=SqliteSaver(conn))


def ask_final(q: str, thread_id: str | None = None):
    thread_id = thread_id or str(uuid.uuid4())   # no id = fresh conversation (eval and judge)
    config = {"configurable": {"thread_id": thread_id}}
    return final_graph.invoke({"question": q}, config)


# CHAT LOOP
if __name__ == "__main__":
    session = input("Session name (same name = same memory): ").strip() or "default"
    while True:
        q = input("\nAsk (or 'exit'): ")
        if q.lower() == "exit":
            break
        if not q.strip():
            continue
        try:
            result = ask_final(q, session)
        except Exception as e:
            print(f"\nModel error, try again: {str(e)[:100]}")
            continue
        print("\n" + result["answer"])
        if result["docs"]:
            sources = sorted({f"{os.path.basename(d.metadata.get('source', '?'))} p.{d.metadata.get('page', 0) + 1}" for d in result["docs"]})
            print(f"\nSources: {sources}")
from langchain_core.tools import tool
from langchain.agents import create_agent
from main import retriever, llm


# TOOL: the agent can call this to search the PDF
@tool
def search_paper(query: str) -> str:
    """Search the 'Attention Is All You Need' paper. Use it for any question about the paper.
    You can call it several times with different queries."""
    docs = retriever.invoke(query)
    return "\n\n".join(
        f"[page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
    )


# AGENT: Gemini decides when to use the tool
agent = create_agent(
    llm,
    [search_paper],
    system_prompt=(
        "You answer questions about the 'Attention Is All You Need' paper. "
        "For greetings or small talk only, reply directly without searching. "
        "For every other question, always use search_paper first, even if you think you know the answer. "
        "Never answer from your own knowledge. "
        "For comparisons or multi-part questions, search once per part. "
        "Answer only from the search results and mention the page numbers. "
        'If the answer is not in the results, say "I don\'t know".'
    ),
)
    

# CHAT LOOP: shows each search the agent makes
if __name__ == "__main__":
    messages = []
    while True:
        q = input("\nAsk (or 'exit'): ")
        if q.lower() == "exit":
            break

        messages.append(("user", q))
        try:
            result = agent.invoke({"messages": messages})
        except Exception as e:
            print(f"\nModel error, try again: {str(e)[:100]}")
            messages.pop()
            continue

        # show the agent's steps (only the new messages)
        for m in result["messages"][len(messages):]:
            for call in getattr(m, "tool_calls", None) or []:
                print(f" searching: {call['args'].get('query')}")

        print("\n" + result["messages"][-1].text)
        messages = result["messages"]

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_google_genai.chat_models import GoogleAPIError
import glob
from sentence_transformers import CrossEncoder
from langchain_core.runnables import RunnableLambda
import os

load_dotenv()

#  MODELS: chat LLM (Gemini) + local embeddings 
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=30, max_retries=5)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#  LOAD PDF AND SPLIT INTO CHUNKS 
docs = []
for path in sorted(glob.glob("data/*.pdf")):
    docs.extend(PyPDFLoader(path).load())  # metadata keeps the file name in "source"
chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
).split_documents(docs)

#  VECTOR DATABASE: build once, then reuse 
if os.path.exists("./chroma_db"):
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
else:
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")

#  RETRIEVE WITH HYBRID SEARCH: keywords (BM25) + meaning (vectors) 
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 10
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5],
)

# Reranker: a small free local model that scores each (question, chunk) pair
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query):
    candidates = hybrid_retriever.invoke(query)        # up to ~20 chunks
    scores = reranker.predict([(query, d.page_content) for d in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:4]]                  # keep the best 4

retriever = RunnableLambda(rerank)

#  REWRITE CHAIN: turns follow-up questions into standalone ones 
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's last question so it makes sense on its own, using the chat history. Return only the question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
rewrite_chain = rewrite_prompt | llm | StrOutputParser()

#  ANSWER CHAIN: answers using retrieved chunks + chat history 
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", 'Answer using only the context below. If the answer is not in the context, say "I don\'t know".\n\nContext:\n{context}'),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
answer_chain = answer_prompt | llm | StrOutputParser()

#  HELPER: join retrieved chunks into one text 
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

def add_pdf(path):
    """Add one PDF to the live index (Chroma + BM25)."""
    global chunks, bm25_retriever, hybrid_retriever
    new_docs = PyPDFLoader(path).load()
    new_chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(new_docs)
    vectorstore.add_documents(new_chunks)
    chunks = chunks + new_chunks
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 10
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )
    return len(new_chunks)

#  CHAT LOOP: rewrite -> retrieve -> answer -> show sources -> save history 
if __name__ == "__main__":
    history = []
    while True:
        q = input("\nAsk (or 'exit'): ")
        if q.lower() == "exit":
            break

        try:
            if history:
                standalone = rewrite_chain.invoke({"history": history, "question": q})
            else:
                standalone = q
            docs = retriever.invoke(standalone)
            answer = answer_chain.invoke({
                "context": format_docs(docs),
                "history": history,
                "question": q,
            })
        except GoogleAPIError as e:
            print(f"\nAPI temporary error (try again in a moment): {e}")
            continue

        print(answer)
        sources = sorted({f"{os.path.basename(d.metadata.get('source', '?'))} p.{d.metadata.get('page', 0) + 1}" for d in docs})
        print(f"\nSources: {sources}")

        history.append(HumanMessage(q))
        history.append(AIMessage(answer))
        history = history[-8:]

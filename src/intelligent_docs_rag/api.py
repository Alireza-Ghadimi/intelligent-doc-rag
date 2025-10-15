from fastapi import FastAPI
from pydantic import BaseModel
from src.intelligent_docs_rag.ingestion import ingest_folder
import subprocess
import json
import chromadb
from chromadb.utils import embedding_functions


app = FastAPI()

class Question(BaseModel):
    query: str


@app.get("/healthz")
def health_check():
    return {"status": "ok"}


@app.post("/ingest")
def ingest_documents():
    try:
        ingest_folder()
        return {"status": "success", "message": "Documents ingested successfully."}
    except Exception as e:
        return {"status": "error", "message": str(e)}
    

@app.post("/ask")
def ask_question(question: Question):
    # 1️⃣ Connect to the local ChromaDB
    client = chromadb.PersistentClient(path="src/data/chroma_db")
    collection = client.get_or_create_collection(
        name="geology_docs",
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    # 2️⃣ Retrieve top matches
    results = collection.query(
        query_texts=[question.query],
        n_results=3
    )
    context_paragraphs = [doc for doc in results["documents"][0]]
    context = "\n\n".join(context_paragraphs)

    # 3️⃣ Generate answer using Llama-3 through Ollama
    prompt = f"""You are a helpful AI assistant.
Use the following paragraphs to answer the user's question.

Context:
{context}

Question: {question.query}

Answer:"""

    try:
        output = subprocess.run(
            ["ollama", "run", "llama3", prompt],
            capture_output=True,
            text=True
        )
        answer = output.stdout.strip()
    except Exception as e:
        answer = f"Ollama error: {e}"

    # 4️⃣ Return everything
    return {
        "answer": answer,
        "references": context_paragraphs,
        "doc_ids": results["metadatas"][0],
    }
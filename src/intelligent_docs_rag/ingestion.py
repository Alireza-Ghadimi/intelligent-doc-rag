from pathlib import Path
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from chromadb.utils import embedding_functions

PDF_DIR = Path("src/data/pdfs")
DB_DIR = Path("src/data/chroma_db")
print("ingestion begins .......")


def parse_pdf(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text")
    return text


def split_paragraphs(text: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    return splitter.split_text(text)


def embed_and_store(paragraphs, doc_id: str):
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name="geology_docs",
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        ),
    )

    for i, para in enumerate(paragraphs):
        pid = f"{doc_id}_p{i}"
        collection.add(
            ids=[pid],
            documents=[para],
            metadatas=[{"doc_id": doc_id, "paragraph_id": pid}],
        )


def ingest_folder():
    
    for pdf in PDF_DIR.glob("*.pdf"):
        doc_id = pdf.stem
        print(f"📘 Ingesting {pdf.name}")
        text = parse_pdf(pdf)
        paragraphs = split_paragraphs(text)
        embed_and_store(paragraphs, doc_id)
        print(f"✅ Finished {pdf.name}")


if __name__ == "__main__":
    ingest_folder()


from pathlib import Path
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


PDF_PATH = Path("data/product_manual.pdf")
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "product_manual"


def ingest_pdf():

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print("Loading product manual...")

    loader = PyPDFLoader(str(PDF_PATH))
    pages = loader.load()

    print(f"Loaded {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(pages)

    for chunk in chunks:
        chunk.metadata["page"] = chunk.metadata.get("page", 0) + 1

    print(f"Created {len(chunks)} chunks")

    # Remove the old database to prevent duplicate chunks
    if Path(CHROMA_PATH).exists():
        shutil.rmtree(CHROMA_PATH)
        print("Old ChromaDB removed")

    print("Creating embeddings...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Storing documents in ChromaDB...")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name=COLLECTION_NAME
    )

    print("PDF successfully stored in ChromaDB!")
    print(f"Total chunks stored: {len(chunks)}")


if __name__ == "__main__":
    ingest_pdf()


from pathlib import Path
import hashlib

import fitz  # PyMuPDF

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
LECTURE_DIR = PROJECT_DIR / "data" / "lectures"
CHROMA_DIR = PROJECT_DIR / "data" / "chroma"

# Embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)


def load_pdfs():
    documents = []

    pdf_files = list(LECTURE_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/lectures.")
        return documents

    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")

        pdf = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number
                    }
                )
            )

        pdf.close()

    return documents


def main():
    LECTURE_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_pdfs()

    if not documents:
        return

    chunks = splitter.split_documents(documents)

    # Stable IDs prevent duplicate chunks on repeated ingestion
    ids = []

    for chunk in chunks:
        identity = (
            chunk.metadata["source"]
            + str(chunk.metadata["page"])
            + chunk.page_content
        )

        ids.append(
            hashlib.sha256(identity.encode("utf-8")).hexdigest()
        )

    vector_store = Chroma(
        collection_name="lecture_notes",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print(f"\nProcessed {len(documents)} PDF pages.")
    print(f"Stored {len(chunks)} text chunks in ChromaDB.")
    print(f"Database location: {CHROMA_DIR}")


if __name__ == "__main__":
    main()

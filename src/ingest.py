import os
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

try:
    from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, INDEX_DIR, PDF_DIR
except ModuleNotFoundError:
    from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, INDEX_DIR, PDF_DIR

DATA_DIR = Path(PDF_DIR)


def load_documents():
    docs = []
    for file in DATA_DIR.glob("*"):
        if file.suffix.lower() == ".pdf":
            print(f"Loading PDF: {file.name}")
            loader = PyPDFLoader(str(file))
            docs.extend(loader.load())
        elif file.suffix.lower() in [".txt", ".md"]:
            print(f"Loading Text/Markdown: {file.name}")
            loader = TextLoader(str(file), encoding="utf-8")
            docs.extend(loader.load())
        else:
            print(f"Skipping unsupported file type: {file.name}")
    return docs


def main():
    print(f"Loading documents from: {DATA_DIR}")
    docs = load_documents()
    print(f"Loaded {len(docs)} pages")

    if not docs:
        print(f"No documents loaded. Please check your folder: {DATA_DIR}")
        return

    print("Chunking ...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")

    print(f"Creating embeddings: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"Building FAISS index with {len(chunks)} chunks ...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(INDEX_DIR, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Index saved to: {INDEX_DIR}")


if __name__ == "__main__":
    main()

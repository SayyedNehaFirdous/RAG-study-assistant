from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

try:
    from src.config import (
        ALLOW_DANGEROUS_DESERIALIZATION,
        EMBEDDING_MODEL,
        INDEX_DIR,
        MODEL_NAME,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
        TOP_K,
    )
    from src.prompts import build_prompt
except ModuleNotFoundError:
    from config import (
        ALLOW_DANGEROUS_DESERIALIZATION,
        EMBEDDING_MODEL,
        INDEX_DIR,
        MODEL_NAME,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
        TOP_K,
    )
    from prompts import build_prompt


def _filename_from_source(source: str) -> str:
    return Path(source).name if source else "unknown"


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_vectorstore():
    index_dir = Path(INDEX_DIR)
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(
            f"Index not found at {index_dir}. Run ingestion first: python -m src.ingest"
        )
    return FAISS.load_local(
        str(index_dir),
        get_embeddings(),
        allow_dangerous_deserialization=ALLOW_DANGEROUS_DESERIALIZATION,
    )


@lru_cache(maxsize=1)
def get_llm():
    if not OPENAI_BASE_URL and OPENAI_API_KEY in {"", "EMPTY"}:
        raise ValueError(
            "OPENAI_API_KEY is missing. Set OPENAI_API_KEY or use OPENAI_BASE_URL with a local-compatible endpoint."
        )
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=0,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        timeout=60,
    )


@lru_cache(maxsize=16)
def get_retriever(top_k: int):
    return get_vectorstore().as_retriever(search_kwargs={"k": int(top_k)})


def format_docs(docs: List[Document]) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "")
        page = doc.metadata.get("page")
        filename = _filename_from_source(source)
        cite = f"[{filename} p. {page + 1}]" if page is not None else f"[{filename}]"
        blocks.append(f"{doc.page_content.strip()}\n{cite}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, top_k: int = TOP_K) -> Dict:
    retriever = get_retriever(int(top_k))
    docs = retriever.invoke(question)

    prompt = build_prompt()
    llm = get_llm()
    messages = prompt.invoke({"context": format_docs(docs), "question": question})
    result = llm.invoke(messages)
    answer_text = result.content if hasattr(result, "content") else str(result)

    uniq = []
    seen = set()
    for doc in docs:
        source = doc.metadata.get("source")
        page = doc.metadata.get("page")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(
            {
                "file": _filename_from_source(source or ""),
                "page": (page or 0) + 1,
                "snippet": doc.page_content[:350].replace("\n", " ").strip(),
            }
        )
    return {"answer": answer_text, "sources": uniq}

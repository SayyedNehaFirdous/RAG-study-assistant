# My Revision LLM

A local RAG-based study assistant for M.Sc. Computer Science notes/books using:
- LangChain
- FAISS
- Sentence Transformers embeddings
- Gradio UI

## Requirements
- Python 3.10+
- `pip`

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create env file:
```powershell
copy .env.example .env
```

## Ingest Documents
Place your `.pdf`, `.txt`, or `.md` files in `data/pdfs/`, then run:
```powershell
python -m src.ingest
```

## Run the App
```powershell
python src\ui.py
```

Open: `http://127.0.0.1:7860`

## Environment Variables
Defined in `.env.example`:
- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `MODEL_NAME`
- `EMBEDDING_MODEL`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `TOP_K`
- `PDF_DIR`
- `INDEX_DIR`
- `ALLOW_DANGEROUS_DESERIALIZATION`

## Security Notes
- Never commit `.env` (contains secrets).
- Rotate API keys immediately if they were exposed.
- Keep `ALLOW_DANGEROUS_DESERIALIZATION=false` unless loading trusted local FAISS indexes.

## Suggested First Commit
Include:
- `src/`
- `requirements.txt`
- `.env.example`
- `.gitignore`
- `README.md`

Exclude:
- `.env`
- `.venv/`
- `data/index/`

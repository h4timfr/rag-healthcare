# Healthcare Document Q&A

A local Streamlit application for asking questions over uploaded healthcare PDFs, with retrieved evidence, document scope controls and source-page references. It is a document-review prototype, not a clinical decision system.

## How it works

```text
PDF -> PyMuPDF -> cleaned overlapping chunks -> MiniLM embeddings -> FAISS
                                       \-> SQLite metadata + FTS5
question + document scope -> hybrid retrieval -> evidence -> Ollama -> answer
```

`all-MiniLM-L6-v2` produces 384-dimensional embeddings. Dense and keyword retrieval are combined with weighted reciprocal-rank fusion. The application resolves explicit document references before retrieving; multi-document analysis is opt-in. SQLite stores text and page metadata, while FAISS stores vectors. Index writes use locking and consistency checks.

The interface supports upload, a document library, scope selection, chat history and deletion. Evidence panels expose the chunks supplied to `llama3.2:3b` through a local Ollama endpoint. Sources identify retrieved context; they do not prove that every generated statement is supported. Inline model citations and factual completeness remain limitations.

## Run locally

Python 3.13 is the documented development runtime. Install Ollama separately and download its model before starting:

```bash
git clone https://github.com/h4timfr/rag-healthcare.git
cd rag-healthcare
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python -m streamlit run app.py
```

Keep the Ollama service running at `http://127.0.0.1:11434`. Model, retrieval and data-path settings are in `src/config.py`; there are no required cloud API keys. The embedding model is downloaded on first use. Once dependencies and models are cached, document processing and generation run locally. Model downloads need network access and sufficient disk/memory.

Use synthetic or appropriately authorized documents. Local PDFs, SQLite records, vectors and chat content can contain sensitive information. This application has no multi-user authentication or audited clinical access-control model; keep it bound to localhost. Text extraction does not provide general OCR for scanned PDFs.

## Tests and evaluation

```bash
python -m pytest -q
# Small model-free processing/storage subset:
python -m pytest tests/test_metadata_store.py tests/test_cleaner.py tests/test_chunker.py tests/test_evaluation_metrics.py -q
```

Three isolated Streamlit smoke tests also passed, covering application startup/rendering with synthetic fixtures. The four-file subset passed **81 tests** during the December 14, 2026 portfolio review. It does not exercise a real LLM or establish clinical accuracy. Other suites cover UI, document isolation, index consistency, prompt construction and retrieval behavior; some need the complete application dependencies. Temporary fixtures and index guards protect the normal document library, but a clean checkout remains the recommended test environment.

Research scripts and recorded results are under `research/`. Their datasets and model settings define each experiment; a stored result is not a new evaluation of the current installation. See the [expanded developer guide](DEVELOPMENT.md) for extraction repair, local data paths, CLI tools and research reproduction details.

Built with Streamlit, PyMuPDF, sentence-transformers, FAISS, SQLite and Ollama. Their licenses apply to those components. No repository-wide license grant is currently included.

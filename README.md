# Religion & Ecology AI Topography

A Streamlit app for creating a connected concept map and using a local retrieval-augmented generation (RAG) pipeline to explore relationships between concepts. The app searches the text files in `documents/` and displays sources for its analyses.

## Requirements

- Git
- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running

The app uses Ollama for text embeddings and answer generation. It also downloads the BGE reranker model from Hugging Face when you first request an analysis; an internet connection is needed for that initial download.

## Clone the repository

```bash
git clone https://github.com/jlai682/rlgn206_final_project.git
cd rlgn206_final_project
```

## Set up the environment

Create and activate a virtual environment from the repository root.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project's pinned Python packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Prepare Ollama

Make sure the Ollama service is running. Install the two models used by the app:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

On systems where Ollama does not start automatically, start it in a separate terminal with:

```bash
ollama serve
```

## Run the application

From the repository root, with the virtual environment activated and Ollama running:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser. On startup, the app ingests the `.txt` files in `documents/` and builds or updates the local vector store in `vectorstore/`.

To explore a relationship, add two topic cards, connect them in the topography, select the connection, and choose **Find connection with AI**.


# My First PDF RAG Application

A beginner-friendly Retrieval Augmented Generation (RAG) application
that allows users to upload a PDF and ask questions about its content.

The application uses free, locally running models and tools.

## 1. Project Overview

This project demonstrates the basic RAG architecture.

PDF → Text Extraction → Chunking → Embeddings →
Similarity Search → LLM → Answer

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application |
| PyPDF | Extract text from PDF |
| Sentence Transformers | Generate embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Similarity calculation |
| Ollama | Run LLM locally |
| Qwen 2.5 1.5B | Generate answers |

All components can run locally without a paid API.

## 3. Project Structure

```text
rag/
│
├── venv/
│
├── app.py
├── pdf_reader.py
├── chunking.py
├── retriever.py
├── requirements.txt
└── README.md
```

## 4. Prerequisites

Install the following:

1. Python 3.11 or 3.12
2. Visual Studio Code (recommended)
3. Ollama for Windows

Download Ollama:

https://ollama.com/download/windows

## 5. Create a Virtual Environment

Open PowerShell in your project directory.

```powershell
cd "C:\Agentic AI\rag"
```

Create a virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate again:

```powershell
venv\Scripts\Activate.ps1
```

## 6. Install Python Dependencies

Run:

```powershell
python -m pip install --upgrade pip
```

Install project dependencies:

```powershell
python -m pip install -r requirements.txt
```

## 7. Download the Local LLM

Make sure Ollama is installed.

Check:

```powershell
ollama --version
```

Download Qwen:

```powershell
ollama pull qwen2.5:1.5b
```

Test the model:

```powershell
ollama run qwen2.5:1.5b
```

To exit the model:

```text
/bye
```

## 8. Run the Application

Make sure your virtual environment is activated.

Run:

```powershell
python -m streamlit run app.py
```

Streamlit will open the application in your browser.

Upload a PDF and ask questions about its contents.

## 9. Example Questions

Try these questions after uploading a PDF:

- What is this document about?
- Explain the main concepts.
- What are the important points?
- Summarize the document.
- Explain a particular topic in simple words.

## 10. How RAG Works

### Step 1: PDF Extraction

The PyPDF library extracts text from the uploaded document.

File: pdf_reader.py

### Step 2: Text Chunking

The extracted text is divided into smaller pieces called chunks.

File: chunking.py

### Step 3: Embeddings

Sentence Transformers converts text chunks into numerical vectors.

Model: all-MiniLM-L6-v2

### Step 4: Similarity Search

NumPy calculates similarity between the user's question and document chunks.

File: retriever.py

### Step 5: LLM Response

The retrieved chunks are included in a prompt and sent to the local Qwen model through Ollama.

File: app.py

### Step 6: Display Answer

Streamlit displays the generated answer in the browser.

## 11. Important RAG Concepts

| Concept | Meaning |
|---|---|
| RAG | Retrieval Augmented Generation |
| Document ingestion | Loading document data |
| Text extraction | Extracting text from documents |
| Chunking | Splitting text into smaller pieces |
| Embeddings | Numerical representation of text |
| Vector | List of numerical values |
| Similarity search | Finding related text |
| Retrieval | Selecting relevant document chunks |
| Prompt | Instructions and context sent to an LLM |
| LLM | Large Language Model |
| Top-K | Number of chunks retrieved |

## 12. Troubleshooting

### Problem 1: Ollama command not recognized

Install Ollama for Windows:

https://ollama.com/download/windows

Restart PowerShell and try:

```powershell
ollama --version
```

### Problem 2: Python package installation fails

Check Python version:

```powershell
python --version
```

Use Python 3.11 or 3.12 if your current version is unsupported.

### Problem 3: Streamlit command not recognized

Try:

```powershell
python -m streamlit run app.py
```

### Problem 4: Ollama model not found

Download the model:

```powershell
ollama pull qwen2.5:1.5b
```

## 13. Learning Roadmap

1. Understand PDF text extraction.
2. Understand text chunking.
3. Learn embeddings.
4. Understand vector similarity.
5. Learn retrieval and Top-K.
6. Understand prompt engineering.
7. Integrate a local LLM.
8. Build the Streamlit application.
9. Learn vector databases.
10. Extend the application with advanced RAG.

## 14. Future Improvements

After understanding the basic application, add:

- ChromaDB for persistent vector storage.
- Better chunking strategies.
- Metadata and page number tracking.
- Hybrid search.
- Reranking.
- RAG evaluation.
- Google Cloud Vertex AI integration.

## 15. Project Goal

The goal is to understand how a RAG application works internally by building each component from scratch using simple Python code.

No paid LLM API is required.

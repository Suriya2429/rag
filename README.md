# 📚 Multiple PDF RAG Application

A beginner-friendly Retrieval-Augmented Generation (RAG) application built using Python, Streamlit, ChromaDB, Sentence Transformers, and Ollama.

This application allows users to upload multiple PDF documents, process their contents, store document embeddings in a vector database, and ask questions across all uploaded documents.

The application retrieves relevant information from the PDFs and uses a locally running Large Language Model (LLM) to generate answers.

---

## 1. Project Overview

### What is RAG?

RAG stands for **Retrieval-Augmented Generation**.

It is an AI architecture that combines information retrieval with Large Language Models.

Instead of asking an LLM to answer a question using only its pre-trained knowledge, RAG first retrieves relevant information from external documents and provides that information to the LLM as context.

### How does this application work?

The application follows two main stages:

**Stage 1: Document Processing and Retrieval**

1. Upload PDF documents.
2. Extract text from PDFs.
3. Split extracted text into smaller chunks.
4. Convert chunks into numerical embeddings.
5. Store embeddings and document information in ChromaDB.
6. Convert the user's question into an embedding.
7. Search for the most relevant document chunks.

**Stage 2: Answer Generation**

1. Collect the retrieved document chunks.
2. Combine the chunks with the user's question.
3. Send the context and question to the local LLM.
4. Generate an answer using the retrieved PDF information.
5. Display the answer and supporting document sources.

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| PyPDF | Extract text from PDF documents |
| Sentence Transformers | Generate text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| Ollama | Run LLM locally |
| Qwen 2.5 1.5B | Local language model |

### Why these technologies?

**Python**

Used to implement document processing, embedding generation, retrieval, and answer generation.

**Streamlit**

Provides a simple web interface for uploading PDF files and asking questions.

**PyPDF**

Extracts text and page information from PDF documents.

**Sentence Transformers**

Converts text into numerical vectors called embeddings.

**ChromaDB**

Stores document chunks, embeddings, and metadata and performs similarity searches.

**Ollama**

Runs the LLM locally without requiring a paid LLM API.

**Qwen 2.5 1.5B**

A relatively small language model suitable for experimenting with local LLM applications.

---

## 3. Project Architecture

```text
                    Multiple PDF Documents
                              |
                              |
                       PDF Upload
                              |
                              |
                        reader.py
                     Extract PDF Text
                              |
                              |
                       chunking.py
                      Create Chunks
                              |
                              |
                       retriever.py
                     Generate Embeddings
                              |
                              |
                         ChromaDB
                       Store Vectors
                              |
                              |
                    User Enters Question
                              |
                              |
                       Create Query
                        Embedding
                              |
                              |
                         ChromaDB
                      Similarity Search
                              |
                              |
                    Retrieve Relevant
                         Chunks
                              |
                              |
                       generator.py
                         Build Prompt
                              |
                              |
                         Ollama LLM
                        Qwen 2.5 1.5B
                              |
                              |
                       Generate Answer
                              |
                              |
                        Streamlit UI
                              |
                              |
                    Answer + PDF Sources
```

---

## 4. Project Folder Structure

```text
rag/
│
├── main.py
│
├── reader.py
│
├── chunking.py
│
├── retriever.py
│
├── generator.py
│
├── requirements.txt
│
├── README.md
│
├── data/
│   └── chroma_db/
│       └── ChromaDB persistent files
│
└── venv/
    └── Python virtual environment
```

### File Descriptions

| File | Responsibility |
|---|---|
| main.py | Streamlit application and workflow orchestration |
| reader.py | Extract text from PDF documents |
| chunking.py | Split extracted text into smaller chunks |
| retriever.py | Generate embeddings, index documents, and retrieve relevant chunks |
| generator.py | Build prompts and generate answers using Ollama |
| requirements.txt | Python dependencies |
| README.md | Project documentation |
| data/chroma_db | Persistent ChromaDB storage |

---

## 5. Prerequisites

Before starting, install the following:

1. Python
2. Visual Studio Code (recommended)
3. Ollama
4. Git (optional)

### Hardware Requirements

This project is designed for local experimentation.

My recommended starting configuration:

- RAM: 8 GB or higher
- GPU: Not mandatory
- Storage: Allow several GB for models, Python packages, and PDF indexes
- Operating System: Windows 10 or Windows 11

**Note:** Running an LLM locally with 8 GB RAM can be slow. Close unnecessary applications while running the model.

---

## 6. Windows Environment Setup

### Step 1: Create the project folder

Open Windows PowerShell.

```powershell
mkdir "C:\Agentic AI\rag"

cd "C:\Agentic AI\rag"
```

### Step 2: Create a Python virtual environment

```powershell
python -m venv venv
```

### Step 3: Activate the virtual environment

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate:

```powershell
.\venv\Scripts\Activate.ps1
```

You should see:

```text
(venv) PS C:\Agentic AI\rag>
```

### Step 4: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

---

## 7. Install Python Dependencies

Create a file named `requirements.txt`.

Add:

```text
streamlit
pypdf
chromadb
sentence-transformers
ollama
```

Install the dependencies:

```powershell
pip install -r requirements.txt
```

**Important:** Use `-r` when installing dependencies from a requirements file.

Incorrect:

```powershell
pip install .\requirements.txt
```

Correct:

```powershell
pip install -r requirements.txt
```

---

## 8. Install Ollama and Download the LLM

Ollama is used to run the language model locally.

### Step 1: Install Ollama

Download Ollama for Windows:

https://ollama.com/download/windows

Install it using the Windows installer.

### Step 2: Verify installation

Open a new PowerShell window and execute:

```powershell
ollama --version
```

If the command is not recognized, verify that Ollama is installed and running. Restart PowerShell after installation.

### Step 3: Download the model

```powershell
ollama pull qwen2.5:1.5b
```

### Step 4: Verify the downloaded model

```powershell
ollama list
```

You should see:

```text
NAME             ID       SIZE
qwen2.5:1.5b     ...      ...
```

### Step 5: Test Ollama

```powershell
ollama run qwen2.5:1.5b
```

Enter a simple question:

```text
What is Retrieval-Augmented Generation?
```

The model should generate a response.

Exit the interactive session using:

```text
/bye
```

---

## 9. Understanding the RAG Components

### 9.1 Document Ingestion

Document ingestion is the process of loading external documents into the RAG system.

In this project:

- User uploads PDF files.
- The application reads the PDF bytes.
- PDF text is extracted page by page.
- Extracted text is passed to the chunking module.

Example:

```text
Employee_Handbook.pdf

Page 1: Company Introduction
Page 2: Leave Policy
Page 3: Employee Benefits
Page 4: Working Hours
```

### 9.2 Text Extraction

The `reader.py` module uses PyPDF to extract text from PDFs.

The extracted output contains:

- Page number
- Page text

Keeping page numbers is important because the application can later show the original source page.

### 9.3 Chunking

Chunking means dividing large documents into smaller text sections.

Why is chunking necessary?

A large PDF may contain thousands of words. Searching the entire document as a single piece of text can reduce retrieval precision.

Smaller chunks make it easier to retrieve information related to a specific question.

Example:

Original text:

```text
Chunk 1: Characters 0–499
Chunk 2: Characters 400–899
Chunk 3: Characters 800–1299
```

Current project configuration:

```python
chunk_size=500
overlap=100
```

This is character-based chunking.

**Chunk overlap** preserves some information between neighbouring chunks so that context is not lost at chunk boundaries.

### 9.4 Embeddings

An embedding is a numerical representation of text.

The project uses:

```text
all-MiniLM-L6-v2
```

This model converts text into a vector containing 384 numerical values.

Example:

```text
Input:
What is BigQuery?

Output:
[0.012, -0.034, 0.056, ...]
```

The actual embedding contains 384 dimensions.

Why embeddings?

They help the application find text with similar meaning, even when the wording is different.

Example:

Question:

```text
What is the purpose of cloud storage?
```

PDF text:

```text
Cloud Storage is an object storage service used
to store and retrieve data.
```

The wording differs, but the semantic meaning is related.

### 9.5 Vector Database

A vector database stores embeddings and associated information.

This project uses ChromaDB.

Each indexed chunk contains:

```text
Document ID
Document Text
Embedding
PDF File Name
PDF Page Number
File Hash
```

Example metadata:

```python
{
    "file_name": "GCP_Guide.pdf",
    "page_number": 5,
    "file_hash": "example_hash"
}
```

ChromaDB allows the application to search for similar vectors.

### 9.6 Similarity Search

Similarity search compares the question embedding with stored document embeddings.

The project uses cosine distance.

General interpretation:

- Smaller cosine distance: More similar.
- Larger cosine distance: Less similar.

The application retrieves the closest document chunks.

### 9.7 Retrieval

Retrieval means finding and returning the most useful document chunks for the user's question.

Current configuration:

```python
top_k=5
```

This means the application requests up to five nearest chunks.

The relevance threshold is an additional experimental filter:

```python
distance_threshold=0.45
```

Chunks with a distance greater than the configured threshold are rejected.

**Important:** 0.45 is not a universal relevance boundary. It must be evaluated and calibrated using actual documents and questions.

### 9.8 Prompt Augmentation

After retrieving relevant chunks, the application combines them with the question.

Example:

```text
Context:

BigQuery is a serverless data warehouse
provided by Google Cloud.

Question:

What is BigQuery?

Instructions:

Answer using only the supplied context.
Do not invent information.
```

The resulting prompt is sent to the LLM.

### 9.9 Generation

The generation module uses Ollama to communicate with Qwen 2.5 1.5B.

The LLM receives:

- User question
- Retrieved document context
- Answering instructions

It then generates an answer.

If the context does not contain enough information, the application should report that the answer is unavailable instead of inventing information.

### 9.10 Source Display

The application displays supporting sources when it generates an answer.

Example:

```text
Answer:

BigQuery is a serverless data warehouse
provided by Google Cloud.

Supporting Sources:

1. GCP_Guide.pdf - Page 5
2. GCP_Guide.pdf - Page 7
```

This helps users verify where the answer originated.

---

## 10. Running the Application

Navigate to the project folder:

```powershell
cd "C:\Agentic AI\rag"
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Start Streamlit:

```powershell
streamlit run main.py
```

The application should open in your default browser.

Default local address:

```text
http://localhost:8501
```

---

## 11. How to Use the Application

### Step 1: Upload PDFs

Select multiple PDF documents using the file uploader.

Example:

```text
01_Employee_Handbook.pdf
02_GCP_Cloud_Guide.pdf
03_Healthcare_Insurance_Guide.pdf
```

### Step 2: Process Documents

Click:

```text
Process All PDFs
```

The application performs:

1. PDF text extraction.
2. Chunk creation.
3. Embedding generation.
4. Vector database indexing.

### Step 3: Verify Indexed Documents

The application displays:

```text
Indexed Documents

Employee_Handbook.pdf (20 chunks)
GCP_Cloud_Guide.pdf (35 chunks)
Healthcare_Insurance_Guide.pdf (25 chunks)
```

The numbers above are illustrative.

### Step 4: Ask Questions

Example:

```text
What is BigQuery?
```

Click Get Answer or press Enter.

### Step 5: View Results

The application displays:

- Generated answer
- Supporting PDF names
- Source page numbers
- Retrieved text
- Cosine distances

---

## 12. Testing the Application

Use these questions to validate the application.

| Question | Expected PDF |
|---|---|
| What is RAG? | RAG Concepts PDF |
| What is document chunking? | RAG Concepts PDF |
| What are embeddings? | RAG Concepts PDF |
| What is BigQuery? | GCP Cloud Guide |
| What is Cloud Storage? | GCP Cloud Guide |
| What is a health insurance waiting period? | Healthcare Guide |
| What is the company's annual leave policy? | Employee Handbook |

The expected answers depend on whether the information is actually present in the uploaded PDFs.

### Test 1: Answerable Question

Question:

```text
What is RAG?
```

Expected behaviour:

- Retrieve relevant chunks.
- Generate an answer.
- Display supporting PDF sources.

### Test 2: Unrelated Question

Question:

```text
Who is the Prime Minister of India?
```

If the information is absent from the uploaded PDFs, the application should display:

```text
No relevant information found in your uploaded PDF documents.
```

It should not display unrelated chunks as supporting sources.

### Test 3: Insufficient Context

If some retrieved passages are related but do not contain enough evidence to answer the question, the application should display an insufficient-information message.

### Test 4: Multiple PDF Search

Question:

```text
What is the relationship between Cloud Storage and BigQuery?
```

The application should retrieve relevant passages from the uploaded GCP documents.

---

## 13. Important RAG Parameters

| Parameter | Current Value | Purpose |
|---|---:|---|
| chunk_size | 500 | Maximum characters per chunk |
| overlap | 100 | Overlapping characters between chunks |
| embedding model | all-MiniLM-L6-v2 | Converts text to embeddings |
| embedding dimensions | 384 | Number of vector dimensions |
| top_k | 5 | Maximum retrieved chunks |
| distance threshold | 0.45 | Experimental retrieval filter |
| LLM | qwen2.5:1.5b | Generates answers |

These are starter-project settings, not universal production settings.

---

## 14. Troubleshooting

### Issue 1: Ollama command not recognized

Error:

```text
ollama is not recognized as an internal or external command
```

Solution:

1. Install Ollama for Windows.
2. Open a new PowerShell window.
3. Execute:

```powershell
ollama --version
```

### Issue 2: Python dependencies not installed

Error:

```text
ModuleNotFoundError
```

Solution:

```powershell
pip install -r requirements.txt
```

### Issue 3: ChromaDB HNSW index error

Example:

```text
Error creating hnsw segment reader:
Nothing found on disk
```

Possible cause:

The persistent ChromaDB index may be corrupted or incomplete.

For this learning project:

1. Stop Streamlit using Ctrl+C.
2. Make sure no other process is using the database.
3. Back up any indexed data you need.
4. Remove the old local database directory if it is corrupted.
5. Restart the application.
6. Upload and process the PDFs again.

Database reset command:

```powershell
Remove-Item -Recurse -Force .\data\chroma_db
```

**Warning:** This removes the indexed vectors and metadata. It does not delete your original PDF files.

### Issue 4: No text extracted from PDF

Possible causes:

- The PDF contains scanned images instead of selectable text.
- The document is password-protected.
- The PDF has unusual encoding or extraction restrictions.

Solution:

Use a text-based PDF for initial testing. OCR can be introduced later for scanned PDFs.

### Issue 5: Incorrect answers

Check the following:

1. Is the correct PDF uploaded?
2. Was the PDF successfully indexed?
3. Is the chunking configuration suitable?
4. Are the retrieved chunks relevant?
5. Is the LLM receiving sufficient context?

Always inspect the retrieved sources before assuming that the LLM is responsible.

### Issue 6: Application is slow

Possible reasons:

- First-time embedding model download.
- Embedding generation for large PDFs.
- Local LLM inference on CPU.
- Limited available RAM.

Suggestions:

- Start with small PDFs.
- Use a smaller number of documents.
- Close unnecessary applications.
- Avoid repeatedly processing the same PDFs.

---

## 15. Current Project Limitations

This is a learning project, not a production-ready enterprise RAG system.

Current limitations include:

1. Basic character-based chunking.
2. No OCR support for scanned PDFs.
3. No hybrid search.
4. No reranking model.
5. Basic cosine-distance filtering.
6. No automated retrieval evaluation.
7. No document deletion interface.
8. No user authentication.
9. No multi-user access control.
10. No advanced conversation memory.
11. No production monitoring or tracing.
12. No automatic recovery of the application's document registry after a fresh Streamlit session.

The ChromaDB collection persists on disk, but the Streamlit session state does not provide a permanent document registry. A persistent registry will be needed to restore the indexed document list after an application restart.

---

## 16. Future Enhancements

After understanding the basic RAG workflow, the following improvements can be implemented.

### Beginner Level

- [ ] Support multiple PDF uploads.
- [ ] Display source document and page number.
- [ ] Improve retrieval relevance filtering.
- [ ] Add document selection.
- [ ] Add document deletion.
- [ ] Improve error handling.
- [ ] Preserve document registry across restarts.

### Intermediate Level

- [ ] Token-based chunking.
- [ ] Recursive character text splitting.
- [ ] Metadata filtering.
- [ ] Hybrid search.
- [ ] Query expansion.
- [ ] Reranking.
- [ ] Conversational RAG.
- [ ] Retrieval evaluation.

### Advanced Level

- [ ] Advanced RAG architecture.
- [ ] Parent-child retrieval.
- [ ] Multi-query retrieval.
- [ ] Context compression.
- [ ] RAGAS evaluation.
- [ ] LLM-as-a-judge.
- [ ] LangGraph integration.
- [ ] FastAPI backend.
- [ ] GCP Vertex AI integration.
- [ ] Enterprise document Q&A system.

---

## 17. Learning Outcomes

After completing this project, you should understand:

- What Retrieval-Augmented Generation is.
- How document ingestion works.
- Why chunking is required.
- How embedding models work.
- How text is converted into vectors.
- What a vector database does.
- How similarity search works.
- How retrieval selects relevant document chunks.
- How prompts are constructed.
- How an LLM generates answers.
- Why retrieval quality affects answer quality.
- How to build a basic multi-document RAG application.

---

## 18. Useful Resources

### Python

https://docs.python.org/3/

### Streamlit

https://docs.streamlit.io/

### ChromaDB

https://docs.trychroma.com/

### Sentence Transformers

https://sbert.net/

### Ollama

https://ollama.com/

### Qwen

https://qwenlm.github.io/

### PyPDF

https://pypdf.readthedocs.io/

---

## 19. Project Summary

This project demonstrates a basic end-to-end RAG architecture using open-source and locally runnable components.

The overall workflow is:

```text
PDF Documents
      |
      v
Text Extraction
      |
      v
Text Chunking
      |
      v
Embedding Generation
      |
      v
ChromaDB Vector Storage
      |
      v
Question Embedding
      |
      v
Similarity Search
      |
      v
Relevant Context Retrieval
      |
      v
Prompt Construction
      |
      v
Local LLM (Ollama)
      |
      v
Answer Generation
      |
      v
Supporting Sources
```

**Project Goal:**

Build a simple multi-document RAG application from scratch and understand every component before moving to advanced RAG and Agentic AI engineering.

---

**Author:** Personal RAG Learning Project

**Language:** Python

**Interface:** Streamlit

**LLM Runtime:** Ollama

**Vector Database:** ChromaDB

**Embedding Model:** all-MiniLM-L6-v2

**Status:** Beginner-level learning project

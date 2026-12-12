
import chromadb
from sentence_transformers import SentenceTransformer


# Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="pdf_collection"
)


# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# Store document chunks
def store_chunks(chunks, file_hash, filename):

    embeddings = embedding_model.encode(
        chunks,
        normalize_embeddings=True
    )

    ids = [
        f"{file_hash}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": filename,
            "source_hash": file_hash,
            "chunk_number": i
        }
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(chunks)


# Retrieve relevant chunks
def retrieve_chunks(question, file_hash, top_k=3):

    # Get matching documents
    stored_documents = collection.get(
        where={"source_hash": file_hash},
        include=["metadatas"]
    )

    # Count matching document IDs
    current_count = len(stored_documents["ids"])

    if current_count == 0:
        return []

    # Convert question into embedding
    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    # Search ChromaDB
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=min(top_k, current_count),
        where={"source_hash": file_hash},
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"]

    if not documents or not documents[0]:
        return []

    return documents[0]

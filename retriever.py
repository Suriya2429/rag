
import chromadb
from sentence_transformers import SentenceTransformer

# Load the embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# One collection for all uploaded PDFs
collection = client.get_or_create_collection(
    name="pdf_documents",
    metadata={"hnsw:space": "cosine"}
)


def create_embeddings(texts):
    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    return embeddings.tolist()



def index_chunks(chunks, file_name, file_hash):

    # Generate embeddings before replacing existing records
    texts = [chunk["text"] for chunk in chunks]

    embeddings = create_embeddings(texts)

    ids = [
        f"{file_hash}_chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "page_number": chunk["page_number"],
            "file_name": file_name,
            "file_hash": file_hash,
            "section": chunk.get("section", "")
        }
        for chunk in chunks
    ]

    # Remove previously indexed chunks for this PDF
    collection.delete(
        where={"file_hash": file_hash}
    )

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(texts)



def retrieve_chunks( question, top_k=5, distance_threshold=0.45 ):

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    question_embedding = create_embeddings([question])

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, total_chunks),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    relevant_chunks = []

    if results["documents"] and results["documents"][0]:

        for i, document in enumerate(results["documents"][0]):

            distance = results["distances"][0][i]

            # Reject unrelated document chunks
            if distance > distance_threshold:
                continue

            metadata = results["metadatas"][0][i]

            relevant_chunks.append({
                "text": document,
                "file_name": metadata["file_name"],
                "page_number": metadata["page_number"],
                "distance": distance
            })

    # Most relevant chunks first
    relevant_chunks.sort(
        key=lambda x: x["distance"]
    )

    return relevant_chunks[:top_k]

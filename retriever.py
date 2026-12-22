import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize persistent ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")


def get_collection(collection_name):

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def create_embeddings(texts):
    embeddings = embedding_model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist()


def index_chunks(collection_name, chunks):

    # Remove previous index for this PDF
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = get_collection(collection_name)

    texts = [chunk["text"] for chunk in chunks]
    ids = [ f"chunk_{i}" for i in range(len(chunks)) ]

    metadatas = [
        {
           "page_number": chunk["page_number"]
        }
        for chunk in chunks
    ]

    embeddings = create_embeddings(texts)

    # Store chunks and embeddings
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    return len(texts)



def retrieve_chunks(collection_name, question, top_k=3, distance_threshold=0.45):

    collection = get_collection(collection_name)

    if collection.count() == 0:
        return []

    question_embedding = create_embeddings([question])

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    if results["documents"]:

        for i, document in enumerate(results["documents"][0]):

            distance = results["distances"][0][i]

            # Reject irrelevant chunks
            if distance > distance_threshold:
                continue

            retrieved_chunks.append({
                "text": document,
                "page_number": results["metadatas"][0][i]["page_number"],
                "distance": distance
            })

    return retrieved_chunks

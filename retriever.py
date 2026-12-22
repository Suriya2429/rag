
import chromadb

from sentence_transformers import SentenceTransformer


# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# Persistent ChromaDB
client = chromadb.PersistentClient(
    path="./data/chroma_db"
)


def get_collection(collection_name):

    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )


def create_embeddings(texts):

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    return embeddings.tolist()


# Index one PDF
def index_chunks(collection_name, chunks, file_name):

    # Replace the old collection if this PDF is reprocessed
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = get_collection(collection_name)

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "page_number": chunk["page_number"],
            "file_name": file_name
        }
        for chunk in chunks
    ]

    embeddings = create_embeddings(texts)

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(texts)


# Retrieve from multiple PDFs
def retrieve_chunks(
    collection_names,
    question,
    top_k=3,
    distance_threshold=0.45
):

    question_embedding = create_embeddings(
        [question]
    )

    all_results = []

    for collection_name in collection_names:

        collection = get_collection(collection_name)

        count = collection.count()

        if count == 0:
            continue

        results = collection.query(
            query_embeddings=question_embedding,
            n_results=min(top_k, count),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        if not results["documents"]:
            continue

        for i, document in enumerate(
            results["documents"][0]
        ):

            distance = results["distances"][0][i]

            if distance > distance_threshold:
                continue

            metadata = results["metadatas"][0][i]

            all_results.append({

                "text": document,

                "page_number": metadata["page_number"],

                "file_name": metadata["file_name"],

                "distance": distance

            })

    # Sort all results by similarity
    all_results.sort(
        key=lambda x: x["distance"]
    )

    # Return the best matching chunks across all PDFs
    return all_results[:top_k]


import streamlit as st
import hashlib

from reader import extract_text_from_pdf

from chunking import create_chunks

from retriever import (
    index_chunks,
    retrieve_chunks,
    create_embeddings
)

from generator import generate_answer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multiple PDF RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multiple PDF RAG Application")

st.write(
    "Upload multiple PDFs, experiment with eight "
    "chunking strategies, and ask questions across documents."
)


# ==========================================
# 2. SESSION STATE
# ==========================================

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = {}


# ==========================================
# 3. CHUNKING CONFIGURATION
# ==========================================

st.header("⚙️ Chunking Configuration")

strategies = [
    "Fixed-size",
    "Sliding-window",
    "Sentence-based",
    "Paragraph-based",
    "Recursive character",
    "Page-based",
    "Semantic",
    "Structure-based"
]

strategy = st.selectbox(
    "Select Chunking Strategy",
    strategies
)

chunk_size = st.number_input(
    "Maximum Chunk Size (characters)",
    min_value=100,
    max_value=2000,
    value=500,
    step=100
)

overlap = 100

if strategy == "Sliding-window":

    overlap = st.number_input(
        "Chunk Overlap (characters)",
        min_value=0,
        max_value=int(chunk_size) - 1,
        value=min(100, int(chunk_size) - 1),
        step=10
    )

similarity_threshold = 0.65

if strategy == "Semantic":

    similarity_threshold = st.slider(
        "Semantic Similarity Threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.65,
        step=0.05
    )

    st.caption(
        "A lower threshold creates more topic boundaries. "
        "A higher threshold generally creates fewer boundaries."
    )


# ==========================================
# 4. PDF UPLOAD
# ==========================================

st.divider()

st.header("📄 Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Select multiple PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# 5. PROCESS PDF DOCUMENTS
# ==========================================

if uploaded_files:

    st.subheader("Selected Documents")

    for pdf in uploaded_files:
        st.write(f"📄 {pdf.name}")

    if st.button(
        "Process All PDFs",
        type="primary"
    ):

        for pdf in uploaded_files:

            pdf_bytes = pdf.getvalue()

            file_hash = hashlib.sha256(
                pdf_bytes
            ).hexdigest()

            existing_doc = (
                st.session_state.indexed_docs.get(file_hash)
            )

            current_config = {
                "strategy": strategy,
                "chunk_size": int(chunk_size),
                "overlap": int(overlap),
                "similarity_threshold": similarity_threshold
            }

            # Skip only when the same PDF has
            # already been indexed with the same settings
            if (
                existing_doc
                and all(
                    existing_doc.get(key) == value
                    for key, value in current_config.items()
                )
            ):

                st.info(
                    f"{pdf.name} is already indexed "
                    "with the selected settings."
                )

                continue

            try:

                with st.spinner(
                    f"Processing {pdf.name}..."
                ):

                    # STEP 1: EXTRACT PDF TEXT
                    pages = extract_text_from_pdf(
                        pdf_bytes
                    )

                    if not pages:

                        st.warning(
                            f"No extractable text found in {pdf.name}."
                        )

                        continue

                    # STEP 2: CREATE CHUNKS
                    chunks = create_chunks(
                        pages=pages,
                        strategy=strategy,
                        chunk_size=int(chunk_size),
                        overlap=int(overlap),
                        embedding_function=create_embeddings,
                        similarity_threshold=similarity_threshold
                    )

                    if not chunks:

                        st.warning(
                            f"No chunks created for {pdf.name}."
                        )

                        continue

                    # STEP 3: INDEX CHUNKS IN CHROMADB
                    total_chunks = index_chunks(
                        chunks,
                        pdf.name,
                        file_hash
                    )

                    # STEP 4: SAVE INDEXING INFORMATION
                    st.session_state.indexed_docs[file_hash] = {
                        "file_name": pdf.name,
                        "total_chunks": total_chunks,
                        **current_config
                    }

                st.success(
                    f"✅ {pdf.name}: {total_chunks} chunks "
                    f"created using {strategy}."
                )

            except Exception as e:

                st.error(
                    f"Error processing {pdf.name}: {e}"
                )


# ==========================================
# 6. DISPLAY INDEXED DOCUMENTS
# ==========================================

if st.session_state.indexed_docs:

    st.divider()

    st.header("📂 Indexed Documents")

    for doc in st.session_state.indexed_docs.values():

        with st.expander(doc["file_name"]):

            st.write(
                f"**Number of chunks:** {doc['total_chunks']}"
            )

            st.write(
                f"**Strategy:** {doc['strategy']}"
            )

            st.write(
                f"**Chunk size:** {doc['chunk_size']}"
            )

            st.write(
                f"**Overlap:** {doc['overlap']}"
            )

            if doc["strategy"] == "Semantic":

                st.write(
                    f"**Similarity threshold:** "
                    f"{doc['similarity_threshold']}"
                )

    st.caption(
        f"Total indexed PDFs: "
        f"{len(st.session_state.indexed_docs)}"
    )


    # ==========================================
    # 7. ASK QUESTIONS
    # ==========================================

    st.divider()

    st.header("💬 Ask Questions Across All PDFs")

    with st.form("question_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is RAG?"
        )

        submitted = st.form_submit_button(
            "Get Answer",
            type="primary"
        )


    # ==========================================
    # 8. RETRIEVAL
    # ==========================================

    if submitted:

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                with st.spinner(
                    "🔍 Searching PDF documents..."
                ):

                    relevant_chunks = retrieve_chunks(
                        question,
                        top_k=5,
                        distance_threshold=0.45
                    )

                if not relevant_chunks:

                    st.warning(
                        "No relevant information found "
                        "in your uploaded PDF documents."
                    )

                    st.info(
                        "Try rephrasing your question or "
                        "upload a document containing the answer."
                    )

                else:

                    # ==========================================
                    # 9. GENERATION
                    # ==========================================

                    with st.spinner(
                        "🤖 Generating answer..."
                    ):

                        answer = generate_answer(
                            question,
                            relevant_chunks
                        )

                    if not answer:

                        st.warning(
                            "Related passages were found, "
                            "but there is insufficient evidence "
                            "to answer your question."
                        )

                    else:

                        st.success(
                            "Answer generated from retrieved context."
                        )

                        st.subheader("📝 Answer")

                        st.write(answer)

                        # ==========================================
                        # 10. SUPPORTING SOURCES
                        # ==========================================

                        st.subheader("📚 Supporting Sources")

                        for i, chunk in enumerate(
                            relevant_chunks
                        ):

                            title = (
                                f"{i + 1}. "
                                f"{chunk['file_name']} - "
                                f"Page {chunk['page_number']}"
                            )

                            with st.expander(title):

                                st.write(chunk["text"])

                                if chunk.get("section"):
                                    st.caption(
                                        f"Section: {chunk['section']}"
                                    )

                                st.caption(
                                    f"Cosine distance: "
                                    f"{chunk['distance']:.4f}"
                                )

            except Exception as e:

                st.error(
                    f"An error occurred: {e}"
                )

else:

    st.info(
        "Upload and process at least one PDF "
        "to start asking questions."
    )


# ==========================================
# END OF APPLICATION
# ==========================================

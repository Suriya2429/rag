
import streamlit as st
import hashlib

from pdf_reader import extract_text_from_pdf
from chunking import create_fixed_chunks
from retriever import index_chunks, retrieve_chunks
from generator import generate_answer


st.set_page_config(
    page_title="My First PDF RAG App",
    page_icon="📚"
)

st.title("📚 My First PDF RAG Application")

st.write(
    "Upload a PDF and ask questions about its content."
)


# Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    # Unique ID for this PDF
    file_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()[:20]

    collection_name = f"pdf_{file_hash}"

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    if st.button("Process PDF"):

        with st.spinner("Reading PDF..."):

            pages = extract_text_from_pdf(pdf_bytes)

        if not pages:

            st.error(
                "No extractable text found. "
                "The PDF may be scanned."
            )

        else:

            with st.spinner("Creating chunks..."):

                chunks = create_fixed_chunks(
                    pages,
                    chunk_size=500,
                    overlap=100
                )

            with st.spinner("Creating embeddings and indexing..."):

                total_chunks = index_chunks(
                    collection_name,
                    chunks
                )

            st.session_state.indexed_hash = file_hash
            st.session_state.collection_name = collection_name

            st.success(
                f"Successfully indexed {total_chunks} chunks!"
            )


# Question answering
if "collection_name" in st.session_state:

    st.divider()

    st.subheader("Ask Questions")

    question = st.text_input(
        "Enter your question"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Retrieving relevant information..."):
                
                relevant_chunks = retrieve_chunks(
                    st.session_state.collection_name,
                    question,
                    top_k=3,
                    distance_threshold=0.45
                )

                if relevant_chunks:

                    answer = generate_answer(
                        question,
                        relevant_chunks
                    )

                    st.subheader("Answer")
                    st.write(answer)

                    st.subheader("Retrieved Sources")

                    for i, chunk in enumerate(relevant_chunks):

                        with st.expander(
                            f"Chunk {i+1} - Page {chunk['page_number']}"
                        ):

                            st.write(chunk["text"])

                            st.caption(
                                f"Distance: {chunk['distance']:.4f}"
                            )

                else:

                    st.warning(
                        "Sorry, I couldn't find relevant information "
                        "to answer your question in the uploaded PDF."
                    )

                    st.info("Retrieved Sources: No relevant chunks found.")

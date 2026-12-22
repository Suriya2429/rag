
import streamlit as st
import hashlib

from reader import extract_text_from_pdf
from chunking import create_fixed_chunks

from retriever import (
    index_chunks,
    retrieve_chunks
)

from generator import generate_answer


st.set_page_config(
    page_title="Multiple PDF RAG",
    page_icon="📚"
)

st.title("📚 Multiple PDF RAG Application")

st.write(
    "Upload multiple PDFs and ask questions across all documents."
)


# Store indexed PDF information
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = {}


# Multiple PDF upload
uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# Display uploaded files
if uploaded_files:

    st.subheader("Uploaded PDF files")

    for pdf in uploaded_files:

        st.write(f"📄 {pdf.name}")


    # Process all PDFs
    if st.button("Process All PDFs"):

        for pdf in uploaded_files:

            pdf_bytes = pdf.getvalue()

            # Generate unique hash
            file_hash = hashlib.sha256(
                pdf_bytes
            ).hexdigest()[:20]

            collection_name = f"pdf_{file_hash}"

            # Skip already indexed PDFs
            if file_hash in st.session_state.indexed_docs:

                st.info(
                    f"{pdf.name} is already indexed."
                )

                continue


            try:

                with st.spinner(
                    f"Processing {pdf.name}..."
                ):

                    # STEP 1: Extract PDF text
                    pages = extract_text_from_pdf(
                        pdf_bytes
                    )

                    if not pages:

                        st.warning(
                            f"No extractable text found in {pdf.name}."
                        )

                        continue


                    # STEP 2: Create chunks
                    chunks = create_fixed_chunks(
                        pages,
                        chunk_size=500,
                        overlap=100
                    )

                    if not chunks:

                        st.warning(
                            f"No chunks created for {pdf.name}."
                        )

                        continue


                    # STEP 3: Create embeddings
                    # STEP 4: Store in ChromaDB
                    total_chunks = index_chunks(
                        collection_name,
                        chunks,
                        pdf.name
                    )


                    # Save PDF information
                    st.session_state.indexed_docs[
                        file_hash
                    ] = {

                        "file_name": pdf.name,

                        "collection_name": collection_name,

                        "total_chunks": total_chunks

                    }


                st.success(
                    f"{pdf.name}: {total_chunks} chunks indexed successfully!"
                )


            except Exception as e:

                st.error(
                    f"Error processing {pdf.name}: {e}"
                )


# Display indexed documents
if st.session_state.indexed_docs:

    st.divider()

    st.subheader("Indexed Documents")

    for doc in st.session_state.indexed_docs.values():

        st.write(
            f"📄 {doc['file_name']} "
            f"({doc['total_chunks']} chunks)"
        )


    # Question answering
    st.divider()

    st.subheader("Ask Questions Across All PDFs")

    question = st.text_input(
        "Enter your question"
    )


    if st.button("Get Answer"):

        if question.strip():

            # Get all collection names
            collection_names = [

                doc["collection_name"]

                for doc in st.session_state.indexed_docs.values()

            ]


            with st.spinner(
                "Searching all PDFs..."
            ):

                # STEP 5: Retrieve relevant chunks
                relevant_chunks = retrieve_chunks(
                    collection_names,
                    question,
                    top_k=3,
                    distance_threshold=0.45
                )


            if relevant_chunks:

                with st.spinner(
                    "Generating answer..."
                ):

                    # STEP 6: Generate answer
                    answer = generate_answer(
                        question,
                        relevant_chunks
                    )


                st.subheader("Answer")

                st.write(answer)


                st.subheader("Retrieved Sources")

                for i, chunk in enumerate(
                    relevant_chunks
                ):

                    with st.expander(
                        f"{i+1}. {chunk['file_name']} "
                        f"- Page {chunk['page_number']}"
                    ):

                        st.write(chunk["text"])

                        st.caption(
                            f"Distance: {chunk['distance']:.4f}"
                        )


            else:

                st.warning(
                    "No relevant information found "
                    "in the uploaded PDFs."
                )


        else:

            st.warning(
                "Please enter a question."
            )


else:

    st.info(
        "Upload and process at least one PDF to start asking questions."
    )

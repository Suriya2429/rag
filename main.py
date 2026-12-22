
import streamlit as st
import hashlib

from reader import extract_text_from_pdf
from chunking import create_fixed_chunks
from retriever import index_chunks, retrieve_chunks
from generator import generate_answer


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Multiple PDF RAG",
    page_icon="📚"
)

st.title("📚 Multiple PDF RAG Application")

st.write(
    "Upload multiple PDFs and ask questions "
    "across all your documents."
)


# ----------------------------------
# SESSION STATE
# ----------------------------------

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = {}


# ----------------------------------
# PDF UPLOAD
# ----------------------------------

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# ----------------------------------
# PROCESS PDF DOCUMENTS
# ----------------------------------

if uploaded_files:

    st.subheader("Uploaded Documents")

    for pdf in uploaded_files:
        st.write(f"📄 {pdf.name}")

    if st.button("Process All PDFs"):

        for pdf in uploaded_files:

            pdf_bytes = pdf.getvalue()

            file_hash = hashlib.sha256(
                pdf_bytes
            ).hexdigest()

            # Avoid processing the same PDF again
            if file_hash in st.session_state.indexed_docs:
                st.info(f"{pdf.name} is already indexed.")
                continue

            try:

                with st.spinner(f"Processing {pdf.name}..."):

                    # Step 1: Extract PDF text
                    pages = extract_text_from_pdf(pdf_bytes)

                    if not pages:
                        st.warning(
                            f"No extractable text found in {pdf.name}"
                        )
                        continue

                    # Step 2: Create chunks
                    chunks = create_fixed_chunks(
                        pages,
                        chunk_size=500,
                        overlap=100
                    )

                    if not chunks:
                        st.warning(
                            f"No chunks created for {pdf.name}"
                        )
                        continue

                    # Step 3: Generate embeddings and store
                    total_chunks = index_chunks(
                        chunks,
                        pdf.name,
                        file_hash
                    )

                    # Save document information
                    st.session_state.indexed_docs[file_hash] = {
                        "file_name": pdf.name,
                        "total_chunks": total_chunks
                    }

                st.success(
                    f"{pdf.name}: {total_chunks} chunks indexed!"
                )

            except Exception as e:
                st.error(
                    f"Error processing {pdf.name}: {e}"
                )


# ----------------------------------
# DISPLAY INDEXED DOCUMENTS
# ----------------------------------

if st.session_state.indexed_docs:

    st.divider()

    st.subheader("Indexed Documents")

    for doc in st.session_state.indexed_docs.values():

        st.write(
            f"📄 {doc['file_name']} "
            f"({doc['total_chunks']} chunks)"
        )

    st.caption(
        f"Total PDFs indexed: "
        f"{len(st.session_state.indexed_docs)}"
    )


    # ----------------------------------
    # QUESTION AND ANSWER
    # ----------------------------------

    st.divider()

    st.subheader("Ask Questions Across All PDFs")

    # Form supports Enter-key submission
    with st.form("question_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is BigQuery?"
        )

        submitted = st.form_submit_button(
            "Get Answer"
        )

    if submitted:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                # Step 1: Retrieve relevant chunks
                with st.spinner("Searching all PDFs..."):

                    relevant_chunks = retrieve_chunks(
                        question,
                        top_k=5
                    )

                if not relevant_chunks:

                    st.warning(
                        "No documents have been indexed yet."
                    )

                else:

                    # Step 2: Generate answer
                    with st.spinner("Generating answer..."):

                        answer = generate_answer(
                            question,
                            relevant_chunks
                        )

                    st.subheader("Answer")

                    st.write(answer)

                    # Step 3: Display sources
                    st.subheader("Retrieved Sources")

                    for i, chunk in enumerate(relevant_chunks):

                        title = (
                            f"{i + 1}. {chunk['file_name']} "
                            f"- Page {chunk['page_number']}"
                        )

                        with st.expander(title):

                            st.write(chunk["text"])

                            st.caption(
                                f"Cosine distance: "
                                f"{chunk['distance']:.4f}"
                            )

            except Exception as e:

                st.error(
                    f"An error occurred while answering: {e}"
                )

else:

    st.info(
        "Upload and process at least one PDF "
        "to start asking questions."
    )

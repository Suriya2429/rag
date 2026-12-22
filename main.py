
import streamlit as st
import hashlib

from reader import extract_text_from_pdf
from chunking import create_fixed_chunks
from retriever import index_chunks, retrieve_chunks
from generator import generate_answer


# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Multiple PDF RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multiple PDF RAG Application")

st.write(
    "Upload multiple PDFs and ask questions "
    "across all your documents."
)


# ----------------------------------
# 2. SESSION STATE
# ----------------------------------

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = {}


# ----------------------------------
# 3. PDF UPLOAD
# ----------------------------------

st.subheader("Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Select PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# ----------------------------------
# 4. PROCESS PDF DOCUMENTS
# ----------------------------------

if uploaded_files:

    st.write("### Selected Documents")

    for pdf in uploaded_files:
        st.write(f"📄 {pdf.name}")

    if st.button("Process All PDFs", type="primary"):

        for pdf in uploaded_files:

            pdf_bytes = pdf.getvalue()

            file_hash = hashlib.sha256(
                pdf_bytes
            ).hexdigest()

            # Check whether PDF is already indexed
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

                    # STEP 2: Create text chunks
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

                    # STEP 3: Create embeddings and store in ChromaDB
                    total_chunks = index_chunks(
                        chunks,
                        pdf.name,
                        file_hash
                    )

                    # STEP 4: Save document information
                    st.session_state.indexed_docs[file_hash] = {
                        "file_name": pdf.name,
                        "total_chunks": total_chunks
                    }

                st.success(
                    f"✅ {pdf.name}: "
                    f"{total_chunks} chunks indexed successfully!"
                )

            except Exception as e:

                st.error(
                    f"Error processing {pdf.name}: {e}"
                )


# ----------------------------------
# 5. DISPLAY INDEXED DOCUMENTS
# ----------------------------------

if st.session_state.indexed_docs:

    st.divider()

    st.subheader("📂 Indexed Documents")

    total_documents = len(
        st.session_state.indexed_docs
    )

    for doc in st.session_state.indexed_docs.values():

        st.write(
            f"📄 {doc['file_name']} "
            f"({doc['total_chunks']} chunks)"
        )

    st.caption(
        f"Total indexed PDFs: {total_documents}"
    )


    # ----------------------------------
    # 6. ASK QUESTIONS
    # ----------------------------------

    st.divider()

    st.subheader("💬 Ask Questions Across All PDFs")

    # Streamlit form supports Enter-key submission
    with st.form("question_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is BigQuery?"
        )

        submitted = st.form_submit_button(
            "Get Answer",
            type="primary"
        )


    # ----------------------------------
    # 7. RETRIEVE AND GENERATE ANSWER
    # ----------------------------------

    if submitted:

        if not question.strip():

            st.warning(
                "Please enter a question before submitting."
            )

        else:

            try:

                # STEP 1: RETRIEVAL
                with st.spinner(
                    "🔍 Searching your PDF documents..."
                ):

                    relevant_chunks = retrieve_chunks(
                        question,
                        top_k=5,
                        distance_threshold=0.45
                    )

                # STEP 2: CHECK RETRIEVAL RESULTS
                if not relevant_chunks:

                    st.warning(
                        "🔍 No relevant information found "
                        "in your uploaded PDF documents."
                    )

                    st.info(
                        "Try using different keywords or a "
                        "more specific question. You can also "
                        "upload a document containing the answer."
                    )

                else:

                    # STEP 3: GENERATE ANSWER
                    with st.spinner(
                        "🤖 Preparing your answer..."
                    ):

                        answer = generate_answer(
                            question,
                            relevant_chunks
                        )

                    # STEP 4: CHECK GENERATED ANSWER
                    if not answer:

                        st.warning(
                            "I found some related passages, "
                            "but they do not contain enough "
                            "information to answer your question."
                        )

                        st.info(
                            "Please try rephrasing your question "
                            "or upload a document containing "
                            "the required information."
                        )

                    else:

                        # STEP 5: DISPLAY ANSWER
                        st.success(
                            "Answer found in your documents."
                        )

                        st.subheader("📝 Answer")

                        st.write(answer)

                        # STEP 6: DISPLAY SUPPORTING SOURCES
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


# ----------------------------------
# END OF APPLICATION
# ----------------------------------

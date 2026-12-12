
import streamlit as st
import ollama
import hashlib

from pdf_reader import extract_text
from chunking import create_chunks
from retriever import store_chunks, retrieve_chunks


# Application configuration
st.set_page_config(
    page_title="PDF RAG Application",
    page_icon="📚"
)

st.title("My PDF RAG Application")

st.write("Upload a PDF and ask questions about it.")


# Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# Process uploaded PDF
if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    st.write("File:", uploaded_file.name)

    if st.session_state.get("indexed_hash") != file_hash:

        if st.button("Process PDF"):

            with st.spinner("Processing PDF..."):

                # Step 1: Extract text
                text = extract_text(pdf_bytes)

                if not text.strip():

                    st.error("No readable text found in PDF.")

                else:

                    # Step 2: Create chunks
                    chunks = create_chunks(text)

                    # Step 3: Store chunks and embeddings
                    total_chunks = store_chunks(
                        chunks,
                        file_hash,
                        uploaded_file.name
                    )

                    st.session_state.indexed_hash = file_hash

                    st.success(
                        f"PDF processed! {total_chunks} chunks stored."
                    )

    else:

        st.success("PDF already processed.")


# Ask questions
if (
    uploaded_file is not None
    and st.session_state.get("indexed_hash")
    == hashlib.sha256(uploaded_file.getvalue()).hexdigest()
):

    st.divider()

    st.subheader("Ask your PDF")

    question = st.text_input(
        "Enter your question"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Searching and generating answer..."):

                # Step 4: Retrieve relevant chunks
                relevant_chunks = retrieve_chunks(
                    question,
                    file_hash,
                    top_k=3
                )

                if not relevant_chunks:

                    st.warning("No relevant content found.")

                else:

                    # Step 5: Prepare context
                    context = "\n\n".join(relevant_chunks)

                    # Step 6: Create prompt
                    prompt = f"""
                    Answer using only the information in the context.

                    If the answer is not available, say so.

                    Context:
                    {context}

                    Question:
                    {question}
                    """

                    # Step 7: Call local LLM
                    response = ollama.chat(
                        model="qwen2.5:1.5b",
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ]
                    )

                    # Step 8: Display answer
                    st.subheader("Answer")

                    st.write(response.message.content)

                    with st.expander("View retrieved chunks"):

                        for index, chunk in enumerate(relevant_chunks):

                            st.write(f"Chunk {index + 1}")

                            st.write(chunk)

                            st.divider()

        else:

            st.warning("Please enter a question.")

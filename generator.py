import ollama

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "No relevant information found in the PDF."

    # Combine retrieved text
    context = "\n\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    # Build prompt
    prompt = f"""
    You are a helpful PDF assistant.

    Answer the question using ONLY the
    information provided in the context.

    If the answer is not available in the
    context, say:
    "The answer is not available in the PDF."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Send prompt to local LLM
    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]

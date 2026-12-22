
import ollama


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return None

    context = "\n\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    prompt = f"""
                You are an accurate PDF question-answering assistant.

                Your task is to answer the user's question using
                ONLY the information in the supplied context.

                Rules:

                1. Do not use your general knowledge.
                2. Do not invent or assume information.
                3. If the context does not contain the answer,
                respond with exactly:
                NOT_FOUND
                4. Give a clear and concise answer.
                5. If possible, mention the relevant facts.

                Context:
                {context}

                Question:
                {question}

                Answer:
            """

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"].strip()

    if answer.upper() == "NOT_FOUND":
        return None

    return answer

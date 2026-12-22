# Chunking Strategy 1 - Fixed Chunking

def create_fixed_chunks(pages, chunk_size=500, overlap=100):
    all_chunks = []
    for page in pages:
        text = page["text"]
        page_number = page["page_number"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                all_chunks.append({
                    "text": chunk_text,
                    "page_number": page_number
                })
            # Move forward while retaining overlap
            start += chunk_size - overlap
    return all_chunks


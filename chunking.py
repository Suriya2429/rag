
import re
import numpy as np


# ==========================================
# COMMON HELPER
# ==========================================

def add_chunk(chunks, text, page_number, section=""):
    text = text.strip()

    if text:
        chunks.append({
            "text": text,
            "page_number": page_number,
            "section": section
        })


def split_by_size(text, chunk_size):
    """Split oversized text into fixed character pieces."""
    return [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
        if text[i:i + chunk_size].strip()
    ]


def split_sentences(text):
    """Simple sentence splitter for learning purposes."""
    return [
        sentence.strip()
        for sentence in re.split(r'(?<=[.!?])\s+', text.strip())
        if sentence.strip()
    ]


# ==========================================
# 1. FIXED-SIZE CHUNKING
# ==========================================

def create_fixed_chunks(pages, chunk_size=500):

    chunks = []

    for page in pages:
        pieces = split_by_size(
            page["text"],
            chunk_size
        )

        for piece in pieces:
            add_chunk(
                chunks,
                piece,
                page["page_number"]
            )

    return chunks


# ==========================================
# 2. SLIDING-WINDOW CHUNKING
# ==========================================

def create_sliding_window_chunks(
    pages,
    chunk_size=500,
    overlap=100
):

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []
    step = chunk_size - overlap

    for page in pages:

        text = page["text"]
        page_number = page["page_number"]

        for start in range(0, len(text), step):

            piece = text[start:start + chunk_size]

            add_chunk(
                chunks,
                piece,
                page_number
            )

    return chunks


# ==========================================
# 3. SENTENCE-BASED CHUNKING
# ==========================================

def create_sentence_chunks(pages, chunk_size=500):

    chunks = []

    for page in pages:

        sentences = split_sentences(page["text"])
        current_chunk = ""

        for sentence in sentences:

            if len(sentence) > chunk_size:

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"]
                )

                current_chunk = ""

                for piece in split_by_size(
                    sentence,
                    chunk_size
                ):
                    add_chunk(
                        chunks,
                        piece,
                        page["page_number"]
                    )

                continue

            candidate = (
                current_chunk + " " + sentence
                if current_chunk
                else sentence
            )

            if len(candidate) <= chunk_size:
                current_chunk = candidate

            else:

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"]
                )

                current_chunk = sentence

        add_chunk(
            chunks,
            current_chunk,
            page["page_number"]
        )

    return chunks


# ==========================================
# 4. PARAGRAPH-BASED CHUNKING
# ==========================================

def create_paragraph_chunks(pages, chunk_size=500):

    chunks = []

    for page in pages:

        paragraphs = re.split(
            r'\n\s*\n',
            page["text"].strip()
        )

        current_chunk = ""

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(paragraph) > chunk_size:

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"]
                )

                current_chunk = ""

                for piece in split_by_size(
                    paragraph,
                    chunk_size
                ):
                    add_chunk(
                        chunks,
                        piece,
                        page["page_number"]
                    )

                continue

            candidate = (
                current_chunk + "\n\n" + paragraph
                if current_chunk
                else paragraph
            )

            if len(candidate) <= chunk_size:
                current_chunk = candidate

            else:

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"]
                )

                current_chunk = paragraph

        add_chunk(
            chunks,
            current_chunk,
            page["page_number"]
        )

    return chunks


# ==========================================
# 5. RECURSIVE CHARACTER CHUNKING
# ==========================================

def recursive_split(text, chunk_size, separators):

    text = text.strip()

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    if not separators:
        return split_by_size(text, chunk_size)

    separator = separators[0]

    if separator == "":
        return split_by_size(text, chunk_size)

    parts = text.split(separator)

    if len(parts) == 1:
        return recursive_split(
            text,
            chunk_size,
            separators[1:]
        )

    chunks = []
    current = ""

    for part in parts:

        part = part.strip()

        if not part:
            continue

        candidate = (
            current + separator + part
            if current
            else part
        )

        if len(candidate) <= chunk_size:
            current = candidate

        else:

            if current:
                chunks.append(current)

            if len(part) > chunk_size:

                chunks.extend(
                    recursive_split(
                        part,
                        chunk_size,
                        separators[1:]
                    )
                )

                current = ""

            else:
                current = part

    if current:
        chunks.append(current)

    return chunks


def create_recursive_chunks(pages, chunk_size=500):

    chunks = []

    separators = [
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]

    for page in pages:

        pieces = recursive_split(
            page["text"],
            chunk_size,
            separators
        )

        for piece in pieces:
            add_chunk(
                chunks,
                piece,
                page["page_number"]
            )

    return chunks


# ==========================================
# 6. PAGE-BASED CHUNKING
# ==========================================

def create_page_chunks(pages, chunk_size=500):

    chunks = []

    for page in pages:

        text = page["text"].strip()

        # Keep the full page together if it fits.
        # Split oversized pages to avoid huge chunks.
        if len(text) <= chunk_size:

            add_chunk(
                chunks,
                text,
                page["page_number"]
            )

        else:

            for piece in split_by_size(
                text,
                chunk_size
            ):
                add_chunk(
                    chunks,
                    piece,
                    page["page_number"]
                )

    return chunks


# ==========================================
# 7. SEMANTIC CHUNKING
# ==========================================

def create_semantic_chunks(
    pages,
    embedding_function,
    chunk_size=500,
    similarity_threshold=0.65
):
    """
    Compare adjacent sentence embeddings.
    Start a new chunk when adjacent sentences
    are sufficiently different in meaning.
    """

    chunks = []

    for page in pages:

        sentences = split_sentences(
            page["text"]
        )

        if not sentences:
            continue

        if len(sentences) == 1:

            add_chunk(
                chunks,
                sentences[0],
                page["page_number"]
            )

            continue

        embeddings = np.array(
            embedding_function(sentences)
        )

        current_chunk = sentences[0]

        for i in range(1, len(sentences)):

            previous_vector = embeddings[i - 1]
            current_vector = embeddings[i]

            denominator = (
                np.linalg.norm(previous_vector)
                * np.linalg.norm(current_vector)
            )

            if denominator == 0:
                similarity = 0
            else:
                similarity = (
                    np.dot(
                        previous_vector,
                        current_vector
                    ) / denominator
                )

            sentence = sentences[i]

            candidate = (
                current_chunk + " " + sentence
            )

            # Split on topic change or size limit
            if (
                similarity < similarity_threshold
                or len(candidate) > chunk_size
            ):

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"]
                )

                current_chunk = sentence

            else:
                current_chunk = candidate

        add_chunk(
            chunks,
            current_chunk,
            page["page_number"]
        )

    return chunks


# ==========================================
# 8. STRUCTURE-BASED CHUNKING
# ==========================================

def create_structure_chunks(pages, chunk_size=500):

    chunks = []

    # Detect common headings:
    # CHAPTER 1
    # 1. Introduction
    # 1.1 Data Processing
    # INTRODUCTION
    heading_pattern = re.compile(
        r'^\s*(?:'
        r'(?:chapter|section)\s+\d+.*'
        r'|\d+(?:\.\d+)*[.)]?\s+.+'
        r'|[A-Z][A-Z\s&:-]{3,}'
        r')\s*$',
        re.IGNORECASE
    )

    for page in pages:

        lines = page["text"].splitlines()

        current_section = "General"
        current_chunk = ""

        for line in lines:

            line = line.strip()

            if not line:
                continue

            is_heading = bool(
                heading_pattern.match(line)
            )

            if is_heading:

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"],
                    current_section
                )

                current_section = line
                current_chunk = ""

                continue

            candidate = (
                current_chunk + "\n" + line
                if current_chunk
                else line
            )

            if len(candidate) <= chunk_size:
                current_chunk = candidate

            else:

                add_chunk(
                    chunks,
                    current_chunk,
                    page["page_number"],
                    current_section
                )

                current_chunk = line

                if len(current_chunk) > chunk_size:

                    pieces = split_by_size(
                        current_chunk,
                        chunk_size
                    )

                    for piece in pieces[:-1]:

                        add_chunk(
                            chunks,
                            piece,
                            page["page_number"],
                            current_section
                        )

                    current_chunk = pieces[-1]

        add_chunk(
            chunks,
            current_chunk,
            page["page_number"],
            current_section
        )

    return chunks


# ==========================================
# MAIN CHUNKING ROUTER
# ==========================================

def create_chunks(
    pages,
    strategy="Fixed-size",
    chunk_size=500,
    overlap=100,
    embedding_function=None,
    similarity_threshold=0.65
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if strategy == "Fixed-size":

        return create_fixed_chunks(
            pages,
            chunk_size
        )

    elif strategy == "Sliding-window":

        return create_sliding_window_chunks(
            pages,
            chunk_size,
            overlap
        )

    elif strategy == "Sentence-based":

        return create_sentence_chunks(
            pages,
            chunk_size
        )

    elif strategy == "Paragraph-based":

        return create_paragraph_chunks(
            pages,
            chunk_size
        )

    elif strategy == "Recursive character":

        return create_recursive_chunks(
            pages,
            chunk_size
        )

    elif strategy == "Page-based":

        return create_page_chunks(
            pages,
            chunk_size
        )

    elif strategy == "Semantic":

        if embedding_function is None:
            raise ValueError(
                "Semantic chunking requires an embedding function."
            )

        return create_semantic_chunks(
            pages,
            embedding_function,
            chunk_size,
            similarity_threshold
        )

    elif strategy == "Structure-based":

        return create_structure_chunks(
            pages,
            chunk_size
        )

    else:

        raise ValueError(
            f"Unsupported strategy: {strategy}"
        )


import os
from pathlib import Path

import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai


# ==========================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PDF_PATH = PROJECT_ROOT / "rag" / "syllabus.pdf"
ENV_PATH = PROJECT_ROOT / ".env"


# ==========================================
# 2. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv(dotenv_path=ENV_PATH, override=True)

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "Gemini API key not found! "
        "Check the .env file in the main project folder."
    )

client = genai.Client(api_key=API_KEY)


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

print("Loading Sentence Transformer model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# ==========================================
# 4. GLOBAL RAG VARIABLES
# ==========================================

chunks = None
index = None


# ==========================================
# 5. EXTRACT TEXT FROM PDF
# ==========================================

def extract_pdf_text(pdf_path):

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Syllabus PDF not found: {pdf_path}"
        )

    reader = PdfReader(str(pdf_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "page": page_number,
                "text": text.strip()
            })

    if not documents:
        raise ValueError(
            "No readable text found in syllabus PDF."
        )

    print(f"PDF loaded: {len(documents)} pages")

    return documents


# ==========================================
# 6. TEXT CHUNKING
# ==========================================

def create_chunks(documents, chunk_size=100, overlap=20):

    chunks_list = []

    for document in documents:

        words = document["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():

                chunks_list.append({
                    "text": chunk_text,
                    "page": document["page"]
                })

            start += chunk_size - overlap

    print(f"Total chunks created: {len(chunks_list)}")

    return chunks_list


# ==========================================
# 7. CREATE EMBEDDINGS AND FAISS INDEX
# ==========================================

def create_vector_database(chunks_list):

    texts = [
        chunk["text"]
        for chunk in chunks_list
    ]

    print("Generating embeddings...")

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    vector_index = faiss.IndexFlatIP(dimension)

    vector_index.add(embeddings)

    print("FAISS vector database created successfully!")

    return vector_index


# ==========================================
# 8. INITIALIZE RAG SYSTEM
# ==========================================

def initialize_rag():

    global chunks, index

    if chunks is not None and index is not None:
        return

    print("Initializing RAG system...")

    # Extract PDF content
    documents = extract_pdf_text(PDF_PATH)

    # Create chunks
    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No syllabus content found.")

    # Create FAISS database
    index = create_vector_database(chunks)

    print("RAG system initialized successfully!")


# ==========================================
# 9. RETRIEVE RELEVANT SYLLABUS CONTENT
# ==========================================

def retrieve_context(question, chunks_list, vector_index, top_k=3):

    if not chunks_list or vector_index is None:
        return "", []

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    k = min(top_k, len(chunks_list))

    scores, indices = vector_index.search(
        query_embedding,
        k
    )

    retrieved_chunks = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index == -1:
            continue

        chunk = chunks_list[chunk_index]

        retrieved_chunks.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "score": float(score)
        })

    context = "\n\n".join(
        [
            f"Page {item['page']}:\n{item['text']}"
            for item in retrieved_chunks
        ]
    )

    return context, retrieved_chunks


# ==========================================
# 10. GENERATE ANSWER USING GEMINI API
# ==========================================

def generate_answer(question, context):

    prompt = f"""
You are an academic syllabus assistant
for the ATRAS Student Performance System.

Answer the student's question using only
the syllabus context provided below.

Instructions:
1. Use simple English.
2. Give clear explanations.
3. Use bullet points where appropriate.
4. Do not invent syllabus topics.
5. If the answer is not available in the
   context, say it is not found in the
   provided syllabus content.

SYLLABUS CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        if response.text:
            return response.text

        return "Gemini returned an empty response."

    except Exception as error:

        return f"Gemini API error: {error}"


# ==========================================
# 11. STREAMLIT FUNCTION
# ==========================================

def ask_syllabus_question(question):

    try:

        if not question or not question.strip():

            return {
                "answer": "Please enter a valid question.",
                "source_pages": []
            }

        # Initialize RAG system
        initialize_rag()

        # Retrieve relevant content
        context, retrieved_chunks = retrieve_context(
            question,
            chunks,
            index
        )

        if not context:

            return {
                "answer": "No relevant syllabus information found.",
                "source_pages": []
            }

        # Generate answer
        answer = generate_answer(
            question,
            context
        )

        # Extract source pages
        source_pages = sorted(
            set(
                item["page"]
                for item in retrieved_chunks
            )
        )

        return {
            "answer": answer,
            "source_pages": source_pages
        }

    except Exception as error:

        return {
            "answer": f"Error while answering: {str(error)}",
            "source_pages": []
        }


# ==========================================
# 12. TERMINAL RAG APPLICATION
# ==========================================

def main():

    print("\n======================================")
    print(" ATRAS STUDENT SYLLABUS RAG SYSTEM")
    print("======================================")

    initialize_rag()

    print("\nRAG system is ready!")
    print("Ask questions about your syllabus.")
    print("Type 'exit' to stop.")

    while True:

        question = input(
            "\nAsk a syllabus question: "
        ).strip()

        if question.lower() == "exit":

            print("\nRAG system stopped. Thank you!")
            break

        if not question:

            print("Please enter a valid question.")
            continue

        result = ask_syllabus_question(question)

        print("\n" + "=" * 50)
        print("ANSWER")
        print("=" * 50)

        print(result["answer"])

        print(
            "\nSOURCE PAGES:",
            result["source_pages"]
        )


# ==========================================
# 13. EXECUTE APPLICATION
# ==========================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nAPPLICATION ERROR:")
        print(error)

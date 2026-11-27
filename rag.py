
import chromadb
from pypdf import PdfReader
from ai import ask_ai_safe

# Persistent vector database
db = chromadb.PersistentClient(path="./chroma_db")

collection = db.get_or_create_collection(
    name="company_documents"
)

# 1. Extract text from PDF
def load_pdf(path):
    reader = PdfReader(path)

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# 2. Split text into chunks
def chunk_text(text, size=400, overlap=50):
    words = text.split()

    chunks = []

    for i in range(0, len(words), size - overlap):
        chunk = words[i:i + size]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


# 3. Build knowledge base
def build_knowledge_base(path):
    text = load_pdf(path)

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No text found in PDF.")

    ids = [f"chunk_{i}" for i in range(len(chunks))]

    collection.upsert(
        documents=chunks,
        ids=ids
    )

    print(f"Knowledge base created: {len(chunks)} chunks")


# 4. Retrieve relevant chunks
def retrieve(question):
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    documents = results["documents"][0]

    return documents


# 5. Generate answer using retrieved context
def answer(question):
    found = retrieve(question)

    context = "\n\n".join(found)

    prompt = f"""
You are a document-based AI assistant.

Answer the user's question using ONLY the context below.

Rules:
- Do not use your own general knowledge.
- Do not invent or assume facts.
- If the answer is not available in the context,
  respond exactly:
  I don't know. The information is not available
  in the provided document.
- Give a short, clear answer.

Context:
{context}

Question:
{question}

Answer:
"""

    return ask_ai_safe(prompt)

import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

# Chat Memory
chat_history = []

# Groq Client
groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Embedding Model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# ChromaDB
client = chromadb.PersistentClient(
    path="./pdf_chroma_db"
)

collection = client.get_collection(
    name="python_book"
)

while True:

    question = input("\nAsk Question (or 'exit'): ")

    if question.lower() == "exit":
        break

    # Convert query to embedding
    query_embedding = model.encode(
        question
    ).tolist()

    # Retrieve top chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    # Build context
    context = "\n\n".join(
        results["documents"][0]
    )

    # Show source pages
    pages = []

    for metadata in results["metadatas"][0]:
        if metadata and "page" in metadata:
            pages.append(metadata["page"])

    print("\nSource Pages:")
    print(sorted(set(pages)))

    # Show retrieved chunks
    print("\nRetrieved Chunks:")
    print("=" * 50)
    print(context[:1000])
    print("=" * 50)

    # Memory
    history_text = "\n".join(chat_history)

    # Prompt
    prompt = f"""
You are a helpful Python tutor.

Conversation History:
{history_text}

Context:
{context}

Question:
{question}

Answer using the context and conversation history.
"""

    print("\nSending request to Groq...")

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("Groq responded!")

    answer = response.choices[0].message.content

    # Save memory
    chat_history.append(
        f"User: {question}"
    )

    chat_history.append(
        f"Assistant: {answer}"
    )

    print("\nAnswer:")
    print(answer)
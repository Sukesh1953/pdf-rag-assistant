import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

# Load Groq
client_groq = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Load Embedding Model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# Load ChromaDB
client_db = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client_db.get_or_create_collection(
    name="my_documents"
)

# User Question
question = input("Ask Question: ")

# Convert question to vector
query_embedding = model.encode(question).tolist()

# Search vector database
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

context = "\n".join(results["documents"][0])

print("\nRetrieved Context:")
print(context)

# Prompt
prompt = f"""
You are a helpful assistant.

Use ONLY the context below to answer.

Context:
{context}

Question:
{question}
"""

# LLM Call
response = client_groq.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nAnswer:")
print(response.choices[0].message.content)
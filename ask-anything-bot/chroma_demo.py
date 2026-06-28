import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="my_documents"

)

documents = [
    "Python is a programming language",
    "Machine learning uses data",
    "Dogs are loyal pets",
    "Startups need customers to grow"
]

for i, doc in enumerate(documents):

    embedding = model.encode(doc).tolist()

    collection.add(
        ids=[str(i)],
        documents=[doc],
        embeddings=[embedding]
    )

print("Documents stored successfully!")
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# Load PDF
loader = PyPDFLoader("data/sample.pdf")
docs = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)

print("Chunks created:", len(chunks))

# Embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# ChromaDB
client = chromadb.PersistentClient(
    path="./pdf_chroma_db"
)

collection = client.get_or_create_collection(
    name="python_book"
)

# Store chunks
for i, chunk in enumerate(chunks):

    embedding = model.encode(
        chunk.page_content
    ).tolist()

    collection.add(
    ids=[str(i)],
    documents=[chunk.page_content],
    embeddings=[embedding],
    metadatas=[
        {
            "page": chunk.metadata["page"]
        }
    ]
)

    if i % 100 == 0:
        print(f"Stored {i} chunks")

print("All chunks stored successfully!")
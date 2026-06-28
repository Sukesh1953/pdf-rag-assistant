from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

text = "Python is a programming language"

embedding = model.encode(text)

print("Embedding:")
print(embedding)

print("\nLength of vector:")
print(len(embedding))
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

documents = [
    "Python is a programming language",
    "Machine learning uses data",
    "Dogs are loyal pets",
    "Startups need customers to grow"
]

query = input("Search: ")

query_embedding = model.encode(query)

best_score = -1
best_document = ""

for doc in documents:

    doc_embedding = model.encode(doc)

    score = cosine_similarity(
        [query_embedding],
        [doc_embedding]
    )[0][0]

    print(f"{doc} --> {score:.4f}")

    if score > best_score:
        best_score = score
        best_document = doc

print("\nBest Match:")
print(best_document)
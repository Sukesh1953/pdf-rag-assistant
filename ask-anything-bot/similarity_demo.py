from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

text1 = "Python programming"
text2 = "Coding with Python"
text3 = "Dogs are loyal pets"

embedding1 = model.encode(text1)
embedding2 = model.encode(text2)
embedding3 = model.encode(text3)

similarity_1_2 = cosine_similarity(
    [embedding1],
    [embedding2]
)

similarity_1_3 = cosine_similarity(
    [embedding1],
    [embedding3]
)

print("Python vs Coding:")
print(similarity_1_2)

print("\nPython vs Dogs:")
print(similarity_1_3)
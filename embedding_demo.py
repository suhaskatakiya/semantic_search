from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Load a pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Our sentences
sentences = [
    "I love learning Python",
    "I enjoy programming in Python",
    "The weather is cold today"
]
# Generate embeddings
embeddings = model.encode(sentences)

# Display results
print("Embeddings:")
print(embeddings)

print("\nShape:")
print(embeddings.shape)

similarity = cosine_similarity(embeddings)

print("\nSimilarity Matrix:")
print(similarity)
print("hello world")


from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Sample text chunks
chunks = [
    "Python is a programming language.",
    "Python is used in data science.",
    "Machine learning uses algorithms.",
    "FAISS is used for vector similarity search."
]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert text into embeddings
embeddings = model.encode(chunks)

# Convert embeddings to NumPy array
embeddings = np.array(embeddings, dtype="float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

# Store embeddings
index.add(embeddings)

print("Total vectors stored:", index.ntotal)

# Search for similar text
query = "What is Python?"
query_embedding = model.encode([query])
query_embedding = np.array(query_embedding, dtype="float32")

distances, results = index.search(query_embedding, k=2)

print("\nSearch Results:")

for result in results[0]:
    print(chunks[result])

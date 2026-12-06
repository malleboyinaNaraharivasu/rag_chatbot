
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
import numpy as np

# 1. Read PDF
reader = PdfReader("sample.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

# 2. Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

if not chunks:
    raise ValueError("No text found in the PDF.")

# 3. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Convert chunks into embeddings
embeddings = model.encode(chunks)

embeddings = np.array(embeddings, dtype="float32")

# 5. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("PDF processed successfully!")
print("Total chunks:", len(chunks))

# 6. Ask a question
query = input("\nAsk a question about your PDF: ")

query_embedding = model.encode([query])

query_embedding = np.array(
    query_embedding,
    dtype="float32"
)

# 7. Search for relevant chunks
distances, results = index.search(query_embedding, k=min(2, len(chunks)))

print("\nRelevant PDF content:")

for result in results[0]:
    print(chunks[result])

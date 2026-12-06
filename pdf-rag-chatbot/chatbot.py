
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
import faiss
import numpy as np

# Load API key
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Google API key not found in .env")

# Read PDF
reader = PdfReader("sample.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

if not chunks:
    raise ValueError("No readable text found in PDF")

# Create embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

embeddings = np.array(embeddings, dtype="float32")

# Store in FAISS
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Load Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

print("PDF Chatbot is ready!")

# Ask questions
while True:

    query = input("\nAsk a question (type exit to stop): ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    # Convert question into embedding
    query_embedding = model.encode([query])

    query_embedding = np.array(
        query_embedding,
        dtype="float32"
    )

    # Retrieve relevant chunks
    k = min(2, len(chunks))

    distances, results = index.search(
        query_embedding, k
    )

    context = "\n".join(
        chunks[i] for i in results[0] if i >= 0
    )

    # Send context to Gemini
    prompt = f"""
    You are a PDF question-answering assistant.

    Answer using only the provided PDF context.
    If the answer is not present, say:
    "The answer is not available in this PDF."

    PDF Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = llm.invoke(prompt)

    print("\nAI Answer:")
    print(response.content)

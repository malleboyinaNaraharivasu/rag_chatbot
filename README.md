# rag_chatbot 

# PDF RAG Chatbot with AI Summarization

An AI-powered PDF chatbot that allows users to upload PDF documents, ask questions, and generate automatic summaries using Retrieval-Augmented Generation (RAG).

## Features

- Upload multiple PDF documents
- Extract text from PDF files
- Split documents into smaller text chunks
- Generate embeddings using Sentence Transformers
- Store and retrieve vectors using FAISS
- Ask questions using Gemini AI
- Retrieve relevant document content
- Display source document and page references
- Generate AI-powered PDF summaries
- Download chat history as PDF
- Download document summaries as text files

## Technologies Used

- Python
- Streamlit
- FAISS
- Google Gemini API
- Sentence Transformers
- LangChain
- PyPDF
- ReportLab
- NumPy

## Project Architecture

1. Upload PDF documents.
2. Extract text using PyPDF.
3. Split text into chunks.
4. Generate embeddings using Sentence Transformers.
5. Store embeddings in FAISS.
6. Retrieve relevant chunks based on user questions.
7. Generate answers using Gemini AI.
8. Generate document summaries.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd pdf-rag-chatbot
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install streamlit numpy faiss-cpu pypdf python-dotenv sentence-transformers langchain-text-splitters langchain-google-genai reportlab
```

## API Configuration

Create a `.env` file in the project folder:

```env
GOOGLE_API_KEY=your_google_api_key
```

Never upload your actual API key to GitHub.

## Run the Application

```bash
python -m streamlit run streamlit_app.py
```

## Author

Dande Durga

GitHub: https://github.com/Dandedurga-5

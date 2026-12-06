
import streamlit as st
import numpy as np
import faiss
import hashlib

from io import BytesIO
from pypdf import PdfReader
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

load_dotenv()

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

[data-testid="stSidebar"] {
    background-color: #eaf0fa;
}

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #243b64;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_gemini():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


model = load_embedding_model()
llm = load_gemini()

# ---------------- CHAT HISTORY PDF ----------------

def create_chat_pdf(messages):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph(
            "PDF AI Chatbot - Chat History",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 20))

    for message in messages:

        role = message["role"].capitalize()
        content = str(message["content"])

        safe_content = (
            content.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br/>")
        )

        story.append(
            Paragraph(
                f"<b>{role}:</b> {safe_content}",
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 12))

        if message.get("sources"):

            story.append(
                Paragraph("<b>Sources:</b>", styles["BodyText"])
            )

            for source in message["sources"]:

                source_text = (
                    f"{source['filename']} - Page {source['page']}"
                )

                story.append(
                    Paragraph(source_text, styles["BodyText"])
                )

            story.append(Spacer(1, 12))

    document.build(story)
    buffer.seek(0)

    return buffer.getvalue()


# ---------------- PDF SUMMARIZATION ----------------

def summarize_pdf(text):

    prompt = f"""
    You are an expert document summarization assistant.

    Read the following PDF content and create a clear summary.

    Include:

    1. Main topic
    2. Important key points
    3. Important facts and findings
    4. Final conclusion

    Use simple English and bullet points.
    Do not invent information.

    PDF CONTENT:

    {text[:25000]}
    """

    response = llm.invoke(prompt)

    if isinstance(response.content, str):
        return response.content

    return str(response.content)


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_hash" not in st.session_state:
    st.session_state.document_hash = None

if "summary" not in st.session_state:
    st.session_state.summary = None

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("📚 PDF Assistant")

    st.write("Your personal document assistant.")

    st.divider()

    st.subheader("Features")

    st.write("📄 Multiple PDF Uploads")
    st.write("🔍 FAISS Vector Search")
    st.write("🤖 Gemini AI")
    st.write("📝 PDF Summarization")
    st.write("📌 Source Page References")
    st.write("💬 Chat History")
    st.write("📥 PDF Chat Export")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Python, FAISS and Gemini")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">📄 Chat with Your PDFs</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload PDF documents, generate summaries and ask questions."
)


# ---------------- PDF UPLOAD ----------------

uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    file_hashes = sorted(
        hashlib.sha256(
            file.name.encode() + file.getvalue()
        ).hexdigest()
        for file in uploaded_files
    )

    current_hash = hashlib.sha256(
        "".join(file_hashes).encode()
    ).hexdigest()


    # ---------------- PROCESS DOCUMENTS ----------------

    if current_hash != st.session_state.document_hash:

        try:

            all_chunks = []
            full_text_parts = []

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            with st.spinner("Processing PDF documents..."):

                for uploaded_file in uploaded_files:

                    reader = PdfReader(
                        BytesIO(uploaded_file.getvalue())
                    )

                    for page_number, page in enumerate(
                        reader.pages, start=1
                    ):

                        page_text = page.extract_text()

                        if not page_text:
                            continue

                        full_text_parts.append(
                            f"\nDocument: {uploaded_file.name}\n"
                            f"Page: {page_number}\n"
                            f"{page_text}"
                        )

                        page_chunks = splitter.split_text(page_text)

                        for chunk in page_chunks:

                            all_chunks.append({
                                "text": chunk,
                                "filename": uploaded_file.name,
                                "page": page_number
                            })


                if not all_chunks:

                    st.error("No readable text found in the PDFs.")
                    st.stop()


                # Generate embeddings

                texts = [
                    item["text"] for item in all_chunks
                ]

                embeddings = model.encode(texts)

                # Create FAISS index

                index = faiss.IndexFlatL2(
                    embeddings.shape[1]
                )

                index.add(
                    np.array(embeddings).astype("float32")
                )

                # Save processed data

                st.session_state.chunks = all_chunks
                st.session_state.index = index

                st.session_state.pdf_text = "\n".join(
                    full_text_parts
                )

                st.session_state.document_hash = current_hash

                # Reset old conversation and summary

                st.session_state.messages = []
                st.session_state.summary = None

            st.success("PDF documents processed successfully!")


        except Exception as e:

            st.error(f"PDF processing error: {e}")
            st.stop()


    # ---------------- DOCUMENT INFORMATION ----------------

    st.divider()

    st.subheader("📁 Uploaded Documents")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("PDF Documents", len(uploaded_files))

    with col2:

        total_pages = sum(
            len(PdfReader(BytesIO(f.getvalue())).pages)
            for f in uploaded_files
        )

        st.metric("Total Pages", total_pages)

    with col3:

        st.metric(
            "Text Chunks",
            len(st.session_state.chunks)
        )

    for file in uploaded_files:
        st.write("📄", file.name)


    # ---------------- PDF SUMMARY SECTION ----------------

    st.divider()

    st.subheader("📝 AI PDF Summarization")

    st.write(
        "Generate a summary of your uploaded PDF documents."
    )

    if st.button(
        "✨ Generate PDF Summary",
        use_container_width=True
    ):

        try:

            with st.spinner("Gemini AI is summarizing your documents..."):

                st.session_state.summary = summarize_pdf(
                    st.session_state.pdf_text
                )

        except Exception as e:

            st.error(f"Summary generation error: {e}")


    if st.session_state.summary:

        st.markdown("### 📋 Document Summary")

        st.markdown(st.session_state.summary)

        st.download_button(
            label="📥 Download Summary as TXT",
            data=st.session_state.summary,
            file_name="PDF_Summary.txt",
            mime="text/plain"
        )


    # ---------------- CHAT HISTORY EXPORT ----------------

    st.divider()

    st.subheader("📥 Export Conversation")

    if st.session_state.messages:

        try:

            pdf_report = create_chat_pdf(
                st.session_state.messages
            )

            st.download_button(
                label="Download Chat History as PDF",
                data=pdf_report,
                file_name="PDF_Chat_History.pdf",
                mime="application/pdf"
            )

        except Exception as e:

            st.error(f"PDF export error: {e}")

    else:

        st.info(
            "Ask a question first to generate your chat report."
        )


    # ---------------- CHAT SECTION ----------------

    st.divider()

    st.subheader("💬 Ask Your Documents")


    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📌 View source references"):

                    for source in message["sources"]:

                        st.markdown(
                            f"**{source['filename']} — Page {source['page']}**"
                        )

                        st.write(source["text"])


    # User question input

    question = st.chat_input(
        "Ask anything about your PDFs..."
    )


    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)


        try:

            # Generate question embedding

            query_embedding = model.encode([question])

            # Retrieve relevant chunks

            distances, indices = st.session_state.index.search(
                np.array(query_embedding).astype("float32"),
                k=min(3, len(st.session_state.chunks))
            )

            retrieved_chunks = [
                st.session_state.chunks[i]
                for i in indices[0]
                if 0 <= i < len(st.session_state.chunks)
            ]

            # Build context

            context_parts = []

            for item in retrieved_chunks:

                context_parts.append(
                    f"""
                    Source: {item['filename']}
                    Page: {item['page']}
                    Content: {item['text']}
                    """
                )

            context = "\n\n".join(context_parts)

            # Gemini prompt

            prompt = f"""
            You are a helpful PDF AI assistant.

            Answer the question using only the supplied PDF content.

            PDF CONTENT:

            {context}

            USER QUESTION:

            {question}

            If the answer is unavailable in the supplied content,
            clearly say that the information is not available.
            """

            # Generate AI response

            with st.chat_message("assistant"):

                with st.spinner("AI is thinking..."):

                    response = llm.invoke(prompt)

                answer = response.content

                if isinstance(answer, list):

                    answer = "\n".join(
                        item.get("text", str(item))
                        if isinstance(item, dict)
                        else str(item)
                        for item in answer
                    )

                st.markdown(answer)

                with st.expander("📌 View retrieved source pages"):

                    for source in retrieved_chunks:

                        st.markdown(
                            f"**{source['filename']} — Page {source['page']}**"
                        )

                        st.write(source["text"])
                        st.divider()


            # Save conversation

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": retrieved_chunks
            })


        except Exception as e:

            st.error(f"AI response error: {e}")


else:

    st.info(
        "👆 Upload one or more PDF documents to get started."
    )

    st.markdown("""
    ### How to use

    1. Upload your PDF documents.
    2. Generate an AI summary.
    3. Ask questions about your documents.
    4. View source page references.
    5. Download your chat history.
    6. Download your PDF summary.
    """)

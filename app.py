import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

# -----------------------------
# Environment
# -----------------------------
load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="PDF Q&A · Gemma3",
    page_icon="📄",
    layout="centered"
)

st.markdown(
    """
    <h1 style="text-align:center;">📄 PDF QnA Bot</h1>
    <p style="text-align:center; color: gray;">
        Ask questions grounded only in your uploaded PDF
    </p>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Session State
# -----------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "response" not in st.session_state:
    st.session_state.response = None

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "📤 Upload a PDF document",
    type=["pdf"]
)

# -----------------------------
# Process PDF
# -----------------------------
if uploaded_file:
    with st.spinner("📚 Processing PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )
        split_docs = splitter.split_documents(documents)

        embeddings = OllamaEmbeddings(model="embeddinggemma")

        st.session_state.vectorstore = Chroma.from_documents(
            split_docs,
            embedding=embeddings
        )

        st.success("✅ PDF processed successfully!")

# -----------------------------
# Prompt
# -----------------------------
prompt = ChatPromptTemplate.from_template(
    """
You are a strict assistant.
Answer the question using ONLY the provided context.
If the answer is not in the context, say:
"The document does not provide this information."

Context:
{context}

Question:
{input}
"""
)

# -----------------------------
# LLM & Chain
# -----------------------------
llm = OllamaLLM(model="gemma3")
output_parser = StrOutputParser()
document_chain = create_stuff_documents_chain(llm, prompt)

# -----------------------------
# Question Input
# -----------------------------
if st.session_state.vectorstore:
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "💬 Ask a question about the PDF",
            placeholder="What is this document about?"
        )
        submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        with st.spinner("🤔 Thinking..."):
            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 3}
            )

            retrieval_chain = create_retrieval_chain(
                retriever,
                document_chain
            )

            result = retrieval_chain.invoke({"input": question})
            st.session_state.response = result["answer"]

# -----------------------------
# Output
# -----------------------------
if st.session_state.response:
    st.markdown("---")
    st.markdown("### 🧠 Answer")
    st.markdown(
        f"""
        <div>
            {st.session_state.response}
        </div>
        """,
        unsafe_allow_html=True
    )

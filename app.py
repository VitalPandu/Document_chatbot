import os
import tempfile
import chromadb
import streamlit as st
import whisper
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate


@st.cache_resource
def load_embedding():
    return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")


@st.cache_resource
def load_llm():
    return Ollama(model="llama3:8b", base_url="http://localhost:11434")


@st.cache_resource
def load_whisper():
    return whisper.load_model("base")


system_prompt = """
        You are a helpful assistant that answers questions based on the provided document context and previous conversations.
        Use the document context to provide accurate and relevant answers to the user's questions.
        If the answer is not found in the document context, respond with "I don't know."
        Always refer to the previous conversations to maintain context and continuity in your responses.

        Previous conversations:
        {history}

        Document context:
        {context}
    """

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()


def process_uploaded_files(uploaded_files):
    embedding = load_embedding()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    new_chunks = []
    newly_processed = []

    for uploaded_file in uploaded_files:
        if uploaded_file.name in st.session_state.processed_files:
            continue

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            chunks = text_splitter.split_documents(documents)
            new_chunks.extend(chunks)
            newly_processed.append(uploaded_file.name)
        finally:
            os.unlink(tmp_path)

    if new_chunks:
        if st.session_state.vector_store is None:
            chroma_client = chromadb.EphemeralClient()
            st.session_state.vector_store = Chroma(
                client=chroma_client,
                collection_name="pdf_collection",
                embedding_function=embedding,
            )
        st.session_state.vector_store.add_documents(new_chunks)
        for name in newly_processed:
            st.session_state.processed_files.add(name)

    return len(new_chunks), newly_processed


st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")

with st.sidebar:
    st.title("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process PDFs", disabled=not uploaded_files):
        with st.spinner("Embedding documents..."):
            count, names = process_uploaded_files(uploaded_files)
        if count > 0:
            st.success(f"Added {count} chunks from {len(names)} file(s).")
        else:
            st.info("All selected files were already processed.")

    if st.session_state.processed_files:
        st.divider()
        st.subheader("Loaded Documents")
        for name in sorted(st.session_state.processed_files):
            st.markdown(f"- {name}")
        st.caption(f"{len(st.session_state.processed_files)} document(s) loaded")

st.title("PDF RAG Chatbot")
st.caption("Powered by Ollama llama3:8b + LangChain + ChromaDB (in-memory)")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

def run_rag(prompt):
    retriever = st.session_state.vector_store.as_retriever()
    relevant_docs = retriever.invoke(prompt)
    context_str = "\n\n".join(doc.page_content for doc in relevant_docs)
    qa_prompt_local = qa_prompt.partial(
        history=st.session_state.chat_history,
        context=context_str,
    )
    llm_chain = {"input": RunnablePassthrough()} | qa_prompt_local | load_llm()
    return llm_chain.invoke(prompt)


def handle_prompt(prompt):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = run_rag(prompt)
        st.markdown(result)
    st.session_state.chat_history.append({"role": "assistant", "content": result})


is_ready = st.session_state.vector_store is not None

audio_input = st.audio_input("Record your question:", disabled=not is_ready)
if audio_input:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_input.getvalue())
        tmp_path = tmp.name
    try:
        prompt = load_whisper().transcribe(tmp_path)["text"].strip()
    finally:
        os.unlink(tmp_path)
    if prompt:
        handle_prompt(prompt)

if prompt := st.chat_input(
    "Ask a question about your documents...",
    disabled=not is_ready,
):
    handle_prompt(prompt)

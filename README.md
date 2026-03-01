# PDF RAG Chatbot

A local, privacy-first chatbot that lets you upload PDF documents and ask questions about them — by typing or by voice. Powered by Ollama (llama3:8b), LangChain, ChromaDB, and Whisper.

## Features

- Upload one or more PDFs at runtime via a browser UI
- Ask questions by **typing** or **recording your voice**
- Answers are grounded in your documents (RAG — Retrieval-Augmented Generation)
- Conversation history is maintained across turns within a session
- Fully local — no data leaves your machine

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.12 | Via Homebrew |
| Ollama | latest | Running in Docker |
| ffmpeg | any | Required by Whisper for audio decoding |

### Install system dependencies

```bash
brew install ffmpeg
```

### Pull the Ollama model into Docker

```bash
docker exec ollama ollama pull llama3:8b
```

> Make sure your Docker container exposes port 11434: `docker run -p 11434:11434 ollama/ollama`

## Setup

```bash
# Clone / navigate to the project folder
cd File_Summary_using_Ollama

# Create a virtual environment
python3.12 -m venv venv
source venv/bin/activate

# Install dependencies
pip install langchain-community langchain-chroma langchain-text-splitters \
            langchain-core sentence-transformers pypdf \
            streamlit openai-whisper chromadb
```

## Running the App

```bash
source venv/bin/activate
streamlit run app.py
```

Opens at **http://localhost:8501**

## How to Use

1. **Upload PDFs** — Use the sidebar to upload one or more PDF files, then click **"Process PDFs"**
2. **Ask by typing** — Type your question in the chat box at the bottom
3. **Ask by voice** — Click the microphone button, speak your question, stop recording — it transcribes and answers automatically
4. **Add more documents** — Upload additional PDFs at any time; they are added to the existing session without resetting the chat

## Project Structure

```
File_Summary_using_Ollama/
├── app.py          # Streamlit web app (main entry point)
├── chatbot.py      # Original CLI-based chatbot (reference)
├── venv/           # Python virtual environment
└── README.md
```

## Architecture

```
PDF Upload
    └── PyPDFLoader → RecursiveCharacterTextSplitter
            └── SentenceTransformerEmbeddings (all-MiniLM-L6-v2)
                    └── ChromaDB (in-memory, per session)

Voice Input                     Text Input
    └── st.audio_input              └── st.chat_input
            └── Whisper (base)              │
                    └──────────────────────┘
                                │
                         ChromaDB retrieval
                                │
                     ChatPromptTemplate + history
                                │
                        Ollama llama3:8b
                                │
                           Response
```

## Notes

- The vector store is **in-memory** — it resets when you close the browser tab or restart the server
- Whisper downloads the `base` model (~140 MB) on first use and caches it locally
- The Whisper warning `FP16 is not supported on CPU; using FP32 instead` is harmless — it just means transcription runs on CPU

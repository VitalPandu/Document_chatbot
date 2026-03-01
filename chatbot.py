import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings

import pickle

directory = "."
all_documents = []

for filename in os.listdir(directory):
    if filename.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(directory, filename))
        documents = loader.load()
        all_documents.extend(documents)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(all_documents)

embedding = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

if os.path.exists("chroma_db"):
    vector_store = Chroma(collection_name="pdf_collection", embedding_function=embedding, persist_directory="chroma_db")
else:
    vector_store = Chroma.from_documents(texts, embedding, collection_name="pdf_collection", persist_directory="chroma_db")

llm = Ollama(model="llama3:8b")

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

qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

def chaining_function():
    retriever = vector_store.as_retriever()
    history = []
    while True:
        query = input("Question:")

        print("User:", query, "\n")
        if query.lower() in ["quit","exit","bye"]:
            print("Bot: Goodbye!")
            break

        history.append({"role": "user", "content": HumanMessage(content=query)})

        if query:
            relevant_docs = retriever.invoke(query)
            context_documents_str = "\n\n".join(doc.page_content for doc in relevant_docs)
        else:
            context_documents_str = ""

        qa_prompt_local  = qa_prompt.partial(
            history=history,
            context=context_documents_str
        )

        llm_chain = {"input": RunnablePassthrough()} | qa_prompt_local | llm
        result = llm_chain.invoke(query)
        history.append({"role": "assistant", "content": AIMessage(content=result)})
        print("Bot:", result, "\n")

chaining_function()        
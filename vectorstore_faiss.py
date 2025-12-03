# vectorstore_faiss.py

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
import os


def build_faiss_index(data_path="docs/"):
    docs = []
    for f in os.listdir(data_path):
        if f.endswith(".txt"):
            loader = TextLoader(os.path.join(data_path, f))
            docs.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(
        model="jeffh/intfloat-multilingual-e5-large-instruct:q8_0")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("faiss_index")
    print("✅ FAISS index created and saved.")


if __name__ == "__main__":
    build_faiss_index()

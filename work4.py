from langchain.agents import create_agent
from langchain_ollama import OllamaEmbeddings
from typing import List
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import bs4
from langchain.tools import tool
from langchain_ollama import ChatOllama


class InstructEmbeddings(OllamaEmbeddings):
    """Custom wrapper for intfloat-multilingual-e5-large-instruct model"""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents with proper instruction"""
        # Add instruction prefix for documents
        instructed_texts = [
            f"Represent this sentence for retrieval: {text}" for text in texts]
        return super().embed_documents(instructed_texts)

    def embed_query(self, text: str) -> List[float]:
        """Embed query with proper instruction"""
        # Add instruction prefix for queries
        instructed_text = f"Represent this sentence for retrieval: {text}"
        return super().embed_documents([instructed_text])[0]


embeddings = InstructEmbeddings(
    model="jeffh/intfloat-multilingual-e5-large-instruct:q8_0",
    base_url="http://localhost:11434"
)

# Get embedding dimension with proper instruction format
embedding_dim = len(embeddings.embed_query("test"))
print(f"Embedding dimension: {embedding_dim}")

index = faiss.IndexFlatL2(embedding_dim)

vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)

# Only keep post title, headers, and content from the full HTML.
bs4_strainer = bs4.SoupStrainer(
    class_=("post-title", "post-header", "post-content"))
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs={"parse_only": bs4_strainer},
)
docs = loader.load()

assert len(docs) == 1
print(f"Total characters: {len(docs[0].page_content)}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # chunk size (characters)
    chunk_overlap=200,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)
all_splits = text_splitter.split_documents(docs)

print(f"Split blog post into {len(all_splits)} sub-documents.")

document_ids = vector_store.add_documents(documents=all_splits)


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

# 툴 기반 체인 생성


# 모델 객체 생성 (리스트가 아닌 객체로)
model = ChatOllama(model="llama3.1:8b")

tools = [retrieve_context]
# If desired, specify custom instructions
prompt = (
    "You have access to a tool that retrieves context from a blog post. "
    "Use the tool to help answer user queries."
)
agent = create_agent(model, tools, system_prompt=prompt)

""" query = (
    "What is the standard method for Task Decomposition?\n\n"
    "Once you get the answer, look up common extensions of that method."
) """
query = (
    "AI 기술 현황에 대해 간략히 설명해줘."
)

for event in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    event["messages"][-1].pretty_print()

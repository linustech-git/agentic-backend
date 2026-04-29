from fastapi import FastAPI
from pydantic import BaseModel
from typing import TypedDict

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langgraph.graph import StateGraph


# =========================
# App Setup
# =========================
app = FastAPI(title="Agentic RAG Practice API")


# =========================
# Models
# =========================
llm = ChatOllama(model="llama3.1")
embedding = OllamaEmbeddings(model="nomic-embed-text")


# =========================
# Load & Prepare Documents
# =========================
loader = TextLoader("../docs/rag.txt")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)

vectorstore = Chroma.from_documents(
    docs,
    embedding
)

retriever = vectorstore.as_retriever()


# =========================
# Request Model
# =========================
class ChatRequest(BaseModel):
    question: str


# =========================
# LangGraph State
# =========================
class GraphState(TypedDict):
    question: str
    context: str
    answer: str


# =========================
# Graph Nodes
# =========================
def retrieve_node(state: GraphState):
    docs = retriever.invoke(state["question"])
    context = "\n\n".join([doc.page_content for doc in docs])

    r
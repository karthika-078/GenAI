
import os

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI


load_dotenv()

app = FastAPI(title="Task 4 - RAG Assistant")

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "product_manual"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME
)

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "RAG API is running"}


@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        return {
            "answer": "I don't know",
            "sources": []
        }

    results = vectorstore.similarity_search(
        question,
        k=3
    )

    if not results:
        return {
            "answer": "I don't know",
            "sources": []
        }

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    sources = sorted(set(
        doc.metadata["page"]
        for doc in results
        if "page" in doc.metadata
    ))

    prompt = f"""
Answer the question using ONLY the provided context.

Rules:
- Do not use outside knowledge.
- Do not guess or invent information.
- If the context does not contain the answer, respond exactly:
  I don't know
- Do not add a full stop after I don't know.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)
    answer = response.content.strip()

    if "i don't know" in answer.lower():
        answer = "I don't know"

    return {
        "answer": answer,
        "sources": sources
    }

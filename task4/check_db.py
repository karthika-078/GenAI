
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
    collection_name="product_manual"
)

print("Total documents:", db._collection.count())

results = db.similarity_search(
    "What is the purpose of this RAG project?",
    k=3
)

print("\nRetrieved documents:", len(results))

for doc in results:
    print("\nPage:", doc.metadata.get("page"))
    print("Content:", doc.page_content[:300])

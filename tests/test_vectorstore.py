
from src.vectorstore import FAISSVectorStore

# Initialize vector store
vectorstore = FAISSVectorStore()

# Example documents
documents = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks with multiple layers.",
    "RAG combines information retrieval with language generation.",
    "Python is a popular programming language for data science.",
    "FAISS is a library for efficient similarity search."
]

# Attach metadata to each document
metadatas = [
    {"source": "ml.txt", "chunk": 0},
    {"source": "ml.txt", "chunk": 1},
    {"source": "rag.txt", "chunk": 0},
    {"source": "python.txt", "chunk": 0},
    {"source": "faiss.txt", "chunk": 0}
]

# Add documents to FAISS
vectorstore.add_documents(
    documents,
    metadatas
)

print("Documents stored:", vectorstore.index.ntotal)

# Search for relevant documents
query = "How does retrieval augmented generation work?"

results = vectorstore.search(
    query,
    top_k=3
)

print("\nSearch results:")

for i, result in enumerate(results, 1):
    print(f"\nResult {i}")
    print("Text:", result["text"])
    print("Score:", round(result["score"], 4))
    print("Metadata:", result["metadata"])

# Save vector database
vectorstore.save_local("vectorstore")

print("\nVector database saved!")

# Load vector database
loaded_store = FAISSVectorStore.load_local(
    "vectorstore"
)

print(
    "Loaded documents:",
    loaded_store.index.ntotal
)

# Test loaded database
loaded_results = loaded_store.search(
    "What is FAISS?",
    top_k=2
)

print("\nLoaded database search:")

for result in loaded_results:
    print(result["text"])

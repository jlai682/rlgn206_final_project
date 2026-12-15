from src.vectorstore import FAISSVectorStore
from src.hybrid_retriever import HybridRetriever


# Initialize vector store
vectorstore = FAISSVectorStore()

# Example documents
documents = [
    "Patient ABC123 was diagnosed with diabetes.",
    "Patient XYZ789 was diagnosed with hypertension.",
    "Diabetes is a chronic metabolic disease.",
    "Machine learning uses data to make predictions.",
    "RAG combines document retrieval with language generation.",
    "FAISS is a library for efficient vector similarity search."
]

metadatas = [
    {"source": "patients.txt", "chunk": 0},
    {"source": "patients.txt", "chunk": 1},
    {"source": "medical.txt", "chunk": 0},
    {"source": "ml.txt", "chunk": 0},
    {"source": "rag.txt", "chunk": 0},
    {"source": "faiss.txt", "chunk": 0}
]

# Add documents to FAISS
vectorstore.add_documents(
    documents,
    metadatas
)

# Initialize hybrid retriever AFTER adding documents
retriever = HybridRetriever(
    vectorstore,
    rrf_k=60
)


# Test 1: Semantic question
query = "What is retrieval augmented generation?"

results = retriever.search(
    query,
    top_k=3
)

print("\nTEST 1: Semantic retrieval")

for result in results:
    print("\nDocument:", result["text"])
    print("RRF score:", result["rrf_score"])
    print("FAISS score:", result["semantic_score"])
    print("BM25 score:", result["bm25_score"])


# Test 2: Exact keyword search
query = "ABC123"

results = retriever.search(
    query,
    top_k=3
)

print("\nTEST 2: Exact keyword retrieval")

for result in results:
    print("\nDocument:", result["text"])
    print("RRF score:", result["rrf_score"])
    print("FAISS score:", result["semantic_score"])
    print("BM25 score:", result["bm25_score"])


# Test 3: Combined search
query = "What condition does patient ABC123 have?"

results = retriever.search(
    query,
    top_k=3
)

print("\nTEST 3: Hybrid retrieval")

for result in results:
    print("\nDocument:", result["text"])
    print("RRF score:", result["rrf_score"])


print("\nHybrid retrieval tests completed!")
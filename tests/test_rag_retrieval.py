
from src.vectorstore import FAISSVectorStore
from src.hybrid_retriever import HybridRetriever
from src.reranker import BGEReranker


# --------------------------------
# 1. Manually supply documents
# --------------------------------

documents = [
    "Python is a popular programming language.",
    "RAG combines document retrieval with language generation.",
    "FAISS is a library for efficient similarity search.",
    "Retrieval augmented generation retrieves relevant "
    "documents before generating an answer.",
    "BM25 is a keyword-based information retrieval algorithm.",
    "Deep learning uses neural networks."
]

metadatas = [
    {"source": "python.txt", "chunk": 0},
    {"source": "rag.txt", "chunk": 0},
    {"source": "faiss.txt", "chunk": 0},
    {"source": "rag.txt", "chunk": 1},
    {"source": "bm25.txt", "chunk": 0},
    {"source": "deep_learning.txt", "chunk": 0}
]


# --------------------------------
# 2. Build FAISS vector database
# --------------------------------

vectorstore = FAISSVectorStore()

vectorstore.add_documents(
    documents,
    metadatas
)


# --------------------------------
# 3. Initialize hybrid retriever
# --------------------------------

hybrid_retriever = HybridRetriever(
    vectorstore=vectorstore
)


# --------------------------------
# 4. Initialize reranker
# --------------------------------

reranker = BGEReranker()


# --------------------------------
# 5. Retrieve candidate documents
# --------------------------------

query = "How does RAG retrieve information?"

candidates = hybrid_retriever.search(
    query=query,
    top_k=5,
    fetch_k=6
)

print("\nHYBRID RETRIEVAL RESULTS")

for result in candidates:
    print(
        round(result["rrf_score"], 5),
        result["text"]
    )


# --------------------------------
# 6. Rerank candidates
# --------------------------------

final_results = reranker.rerank(
    query=query,
    documents=candidates,
    top_k=3
)

print("\nRERANKED RESULTS")

for i, result in enumerate(final_results, 1):

    print(f"\nRank {i}")
    print("Text:", result["text"])
    print(
        "RRF score:",
        round(result["rrf_score"], 5)
    )
    print(
        "Rerank score:",
        round(result["rerank_score"], 4)
    )


print("\nRetrieval pipeline completed!")

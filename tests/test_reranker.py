
from src.reranker import BGEReranker


# Initialize reranker
reranker = BGEReranker()

# Manually supplied candidate documents
documents = [
    {
        "text": "Python is a popular programming language.",
        "metadata": {"source": "python.txt"}
    },
    {
        "text": "RAG combines retrieval and generation to "
                "provide language models with external information.",
        "metadata": {"source": "rag.txt"}
    },
    {
        "text": "FAISS is a library for efficient similarity search.",
        "metadata": {"source": "faiss.txt"}
    },
    {
        "text": "Retrieval augmented generation retrieves "
                "relevant documents before generating an answer.",
        "metadata": {"source": "rag2.txt"}
    }
]

query = "How does retrieval augmented generation work?"

# Rerank documents
results = reranker.rerank(
    query=query,
    documents=documents,
    top_k=3
)

# Display results
for i, result in enumerate(results, 1):

    print(f"\nRank {i}")
    print("Text:", result["text"])
    print("Score:", round(result["rerank_score"], 4))
    print("Source:", result["metadata"]["source"])

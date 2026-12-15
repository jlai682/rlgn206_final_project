
from src.embeddings import OllamaEmbeddings

embedding_model = OllamaEmbeddings()

documents = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks.",
    "RAG retrieves relevant documents before generating answers."
]

# Generate document embeddings
vectors = embedding_model.embed_documents(documents)

print("Number of embeddings:", len(vectors))
print("Embedding dimensions:", len(vectors[0]))

# Generate query embedding
query_vector = embedding_model.embed_query(
    "What is retrieval augmented generation?"
)

print("Query dimensions:", len(query_vector))

# Verify dimensions match
assert len(vectors[0]) == len(query_vector)

print("Embedding pipeline working!")

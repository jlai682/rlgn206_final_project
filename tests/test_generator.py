
from src.generator import OllamaGenerator


# Initialize generator
generator = OllamaGenerator(
    model_name="llama3.2",
    temperature=0.1
)


# Manually supplied documents
documents = [
    {
        "text": (
            "Retrieval Augmented Generation (RAG) "
            "combines information retrieval with "
            "language generation."
        ),
        "metadata": {
            "source": "rag.txt",
            "chunk": 0
        }
    },
    {
        "text": (
            "RAG retrieves relevant documents and "
            "provides them as context to a language "
            "model before generating an answer."
        ),
        "metadata": {
            "source": "rag.txt",
            "chunk": 1
        }
    },
    {
        "text": (
            "Language models generate natural language "
            "responses based on their input context."
        ),
        "metadata": {
            "source": "llm.txt",
            "chunk": 0
        }
    }
]


# Test 1: Question supported by documents
query = "How does RAG work?"

result = generator.generate(
    query=query,
    documents=documents
)

print("\nTEST 1: Supported question")

print("\nAnswer:")
print(result["answer"])

print("\nSources:")

for source in result["sources"]:
    print(
        source["source_id"],
        source["source"],
        source["chunk"]
    )


# Test 2: Question not supported by documents
query = "Who invented the Python programming language?"

result = generator.generate(
    query=query,
    documents=documents
)

print("\nTEST 2: Unsupported question")

print("\nAnswer:")
print(result["answer"])


# Test 3: No documents supplied
result = generator.generate(
    query="What is RAG?",
    documents=[]
)

print("\nTEST 3: Empty context")
print(result["answer"])


print("\nGenerator tests completed!")

from src.pipeline import RAGPipeline


# Initialize the pipeline
rag = RAGPipeline(
    documents_dir="documents",
    vectorstore_dir="vectorstore"
)


# Ingest TXT files
rag.ingest()


# Ask a question
query = "What do you know about Machine Learning"

response = rag.ask(query)


# Display answer
print("\n" + "=" * 60)
print("QUESTION")
print("=" * 60)

print(query)


print("\n" + "=" * 60)
print("ANSWER")
print("=" * 60)

print(response["answer"])


print("\n" + "=" * 60)
print("SOURCES")
print("=" * 60)

for source in response["sources"]:

    print(f"\nSource: {source['source']}")
    print(f"Chunk: {source['chunk']}")
    print(f"Source ID: {source['source_id']}")
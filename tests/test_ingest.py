from src.ingest import TextIngestor


ingestor = TextIngestor(
    chunk_size=200,
    chunk_overlap=50
)

documents = ingestor.ingest_directory(
    "documents"
)

print("\n--- RESULTS ---")

for i, document in enumerate(documents):

    print(f"\nChunk {i}")
    print("Metadata:", document["metadata"])
    print("Text:", document["text"])
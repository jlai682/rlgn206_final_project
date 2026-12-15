import os

from src.ingest import TextIngestor
from src.embeddings import OllamaEmbeddings
from src.vectorstore import FAISSVectorStore
from src.hybrid_retriever import HybridRetriever
from src.reranker import BGEReranker
from src.generator import OllamaGenerator


class RAGPipeline:

    def __init__(
        self,
        documents_dir="documents",
        vectorstore_dir="vectorstore",
        chunk_size=500,
        chunk_overlap=100,
        retrieval_k=10,
        final_k=3
    ):

        self.documents_dir = documents_dir
        self.vectorstore_dir = vectorstore_dir
        self.retrieval_k = retrieval_k
        self.final_k = final_k

        # Document ingestion
        self.ingestor = TextIngestor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        # Embeddings
        self.embeddings = OllamaEmbeddings()

        # FAISS vector database
        self.vectorstore = FAISSVectorStore(
            embedding_model=self.embeddings
        )

        # These are initialized after documents are added
        self.retriever = None
        self.reranker = None

        # LLM
        self.generator = OllamaGenerator(
            model_name="llama3.2"
        )

    def ingest(self, directory=None):

        if directory is None:
            directory = self.documents_dir

        print("\n--- INGESTION ---")

        # 1. Read and chunk TXT files
        documents = self.ingestor.ingest_directory(directory)

        if not documents:
            raise ValueError(
                f"No TXT documents found in {directory}"
            )

        # 2. Separate text and metadata
        texts = [
            document["text"]
            for document in documents
        ]

        metadatas = [
            document["metadata"]
            for document in documents
        ]

        # 3. Add embeddings and documents to FAISS
        self.vectorstore.add_documents(
            texts,
            metadatas
        )

        # 4. Save FAISS database
        self.vectorstore.save_local(
            self.vectorstore_dir
        )

        # 5. Build hybrid retriever AFTER ingestion
        self.retriever = HybridRetriever(
            vectorstore=self.vectorstore
        )

        print("\nIngestion complete!")
        print(f"Documents/chunks added: {len(texts)}")

        return len(texts)

    def load(self):

        print("\n--- LOADING VECTOR DATABASE ---")

        index_path = os.path.join(
            self.vectorstore_dir,
            "index.faiss"
        )

        documents_path = os.path.join(
            self.vectorstore_dir,
            "documents.json"
        )

        if not (
            os.path.exists(index_path)
            and os.path.exists(documents_path)
        ):
            raise FileNotFoundError(
                "Vector database not found. Run rag.ingest() first."
            )

        # Load previously saved FAISS database
        self.vectorstore = FAISSVectorStore.load_local(
            self.vectorstore_dir,
            embedding_model=self.embeddings
        )

        # Rebuild BM25 from the loaded documents
        self.retriever = HybridRetriever(
            vectorstore=self.vectorstore
        )

        print(
            f"Loaded {len(self.vectorstore.documents)} chunks."
        )

    def ask(self, query):

        if not self.vectorstore.documents:
            raise ValueError(
                "No documents available. Run ingest() or load() first."
            )

        if self.retriever is None:
            self.retriever = HybridRetriever(
                vectorstore=self.vectorstore
            )

        print("\n--- RETRIEVAL ---")

        # 1. Hybrid retrieval: FAISS + BM25 + RRF
        retrieved_documents = self.retriever.search(
            query,
            top_k=self.retrieval_k,
            fetch_k=self.retrieval_k
        )
        '''
        if not retrieved_documents:
            return {
                "answer": "I couldn't find relevant information in the documents.",
                "sources": [],
                "retrieved_documents": []
            }
        '''
        print(
            f"Retrieved {len(retrieved_documents)} chunks."
        )

        # 2. BGE reranking
        print("\n--- RERANKING ---")

        if self.reranker is None:
            self.reranker = BGEReranker()

        reranked_documents = self.reranker.rerank(
            query,
            retrieved_documents,
            top_k=self.final_k
        )

        print(
            f"Selected {len(reranked_documents)} chunks."
        )

        # 3. Generate answer with Llama 3.2
        print("\n--- GENERATION ---")

        result = self.generator.generate(
            query,
            reranked_documents
        )

        print("\n--- DONE ---")

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_documents": reranked_documents
        }


import os
import json
import faiss
import numpy as np

from typing import List, Dict, Optional
from src.embeddings import OllamaEmbeddings

'''
    Class for managing a FAISS vector store.
'''
class FAISSVectorStore:

    def __init__(self, embedding_model: Optional[OllamaEmbeddings] = None):
        self.embedding_model = (embedding_model or OllamaEmbeddings())

        self.index = None
        self.documents = []

    '''
        Generate embeddings and add documents to FAISS.
        @param texts: A list of strings, where each string is a document chunk to be added.
        @param metadatas: An optional list of dictionaries containing metadata for each document chunk.
    '''
    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict]] = None):
        if not texts:
            return

        if metadatas is None:
            metadatas = [{} for _ in texts]

        if len(texts) != len(metadatas):
            raise ValueError("Texts and metadatas must have equal lengths.")

        # Generate embeddings using Ollama
        embeddings = self.embedding_model.embed_documents(texts)

        # Convert to NumPy float32
        vectors = np.array(embeddings, dtype=np.float32)

        # Normalize vectors for cosine similarity
        faiss.normalize_L2(vectors)

        # Create FAISS index if it doesn't exist
        if self.index is None:
            dimension = vectors.shape[1]

            self.index = faiss.IndexFlatIP(dimension)

        elif vectors.shape[1] != self.index.d:
            raise ValueError("Embedding dimensions do not match.")

        # Add vectors to FAISS
        self.index.add(vectors)

        # Store corresponding document information
        for text, metadata in zip(texts, metadatas):
            self.documents.append({
                "text": text,
                "metadata": metadata
            })

    '''
        Retrieve the most similar document chunks.
        @param query: A string representing the user query.
        @param top_k: The number of top similar documents to retrieve. Default is 3.
        @return: A list of dictionaries containing the text, metadata, and similarity score for each retrieved document chunk.
    '''
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if self.index is None or self.index.ntotal == 0:
            return []

        # Embed the user query
        query_embedding = self.embedding_model.embed_query(query)

        query_vector = np.array([query_embedding], dtype=np.float32)

        # Normalize query vector
        faiss.normalize_L2(query_vector)

        # Search FAISS
        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            document = self.documents[idx]

            results.append({
                "index": int(idx),
                "text": document["text"],
                "metadata": document["metadata"],
                "score": float(score)
            })

        return results

    '''
        Save FAISS index and document metadata.
        @param path: The directory path where the index and metadata will be saved.
    '''
    def save_local(self, path: str):

        if self.index is None:
            raise ValueError("Cannot save an empty index.")

        os.makedirs(path, exist_ok=True)

        # Save FAISS index
        faiss.write_index(
            self.index,
            os.path.join(path, "index.faiss")
        )

        # Save document metadata
        with open(os.path.join(path, "documents.json"), "w", encoding="utf-8") as f:
            json.dump(
                self.documents,
                f,
                ensure_ascii=False,
                indent=4
            )

    '''
        Load an existing FAISS index.
        @param path: The directory path where the index and metadata are saved.
        @param embedding_model: An optional OllamaEmbeddings instance to use for generating embeddings. If not provided, a new instance will be created.
        @return: An instance of FAISSVectorStore with the loaded index and documents.
    '''
    @classmethod
    def load_local(cls, path: str, embedding_model: Optional[OllamaEmbeddings] = None):
        store = cls(embedding_model)

        index_path = os.path.join(path, "index.faiss")
        documents_path = os.path.join(
            path, "documents.json"
        )

        store.index = faiss.read_index(index_path)

        with open(documents_path, "r", encoding="utf-8") as f:
            store.documents = json.load(f)

        if store.index.ntotal != len(store.documents):
            raise ValueError(
                "FAISS index and document metadata are inconsistent."
            )

        return store

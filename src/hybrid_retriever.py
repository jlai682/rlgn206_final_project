
import re
from typing import List, Dict

from rank_bm25 import BM25Okapi

'''
    Class for retrieving documents using the BM25 algorithm.
'''
class BM25Retriever:

    def __init__(self, documents: List[Dict]):
        """
        documents format:
        [
            {"text": "...", "metadata": {...}},
            ...
        ]
        """

        self.documents = documents

        # Tokenize documents
        self.tokenized_documents = [self._tokenize(doc["text"]) for doc in documents]

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_documents)

    '''
        Tokenize a given text into lowercase words.
        @param text: The text to be tokenized.
        @return: A list of lowercase tokens extracted from the text.
    '''
    @staticmethod
    def _tokenize(text: str) -> List[str]:

        return re.findall(r"\b\w+\b", text.lower())

    '''
        Search for relevant documents based on a query using the BM25 algorithm.
        @param query: The user query to search for relevant documents.
        @param top_k: The number of top relevant documents to return. Default is 3.
        @return: A list of dictionaries containing the index, text, metadata, and score 
        of the top relevant documents.
    '''
    def search(self, query: str, top_k: int = 3) -> List[Dict]:

        if not self.documents or top_k <= 0:
            return []

        # Tokenize query
        tokenized_query = self._tokenize(query)

        if not tokenized_query:
            return []

        # Calculate BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Rank documents by score
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []

        for idx in ranked_indices:

            # Don't return documents with no matching terms
            if scores[idx] <= 0:
                continue

            doc = self.documents[idx]

            results.append({
                "index": idx,
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": float(scores[idx])
            })

            if len(results) >= top_k:
                break

        return results


from src.vectorstore import FAISSVectorStore

'''
    Class for hybrid retrieval combining semantic search (FAISS) and keyword search (BM25).
'''
class HybridRetriever:

    def __init__(self, vectorstore: FAISSVectorStore, rrf_k: int = 60):
        self.vectorstore = vectorstore
        self.rrf_k = rrf_k

        # Build BM25 using the same documents as FAISS
        self.bm25 = BM25Retriever(vectorstore.documents)

    '''
        Retrieve the most relevant documents using a hybrid approach combining semantic 
        search and keyword search.
        @param query: The user query to search for relevant documents.
        @param top_k: The number of top relevant documents to return. Default is 3.
        @param fetch_k: The number of candidates to fetch from each retrieval method 
        before fusion. Default is 10.
        @return: A list of dictionaries containing the index, text, metadata, RRF score, 
        semantic score, and BM25 score of the top relevant documents.
    '''
    def search(self, query: str, top_k: int = 3, fetch_k: int = 10) -> List[Dict]:
        if top_k <= 0:
            return []

        # Retrieve candidates from both systems
        semantic_results = self.vectorstore.search(query, top_k=fetch_k)

        keyword_results = self.bm25.search(query, top_k=fetch_k)

        # Store combined rankings
        fused_results = {}

        # Add semantic search rankings
        for rank, result in enumerate(semantic_results, start=1):

            idx = result["index"]

            if idx not in fused_results:
                fused_results[idx] = {
                    "index": idx,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "semantic_score": None,
                    "bm25_score": None
                }

            fused_results[idx]["rrf_score"] += (1 / (self.rrf_k + rank))

            fused_results[idx]["semantic_score"] = (result["score"])

        # Add BM25 rankings
        for rank, result in enumerate(keyword_results, start=1):

            idx = result["index"]

            if idx not in fused_results:
                fused_results[idx] = {
                    "index": idx,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "semantic_score": None,
                    "bm25_score": None
                }

            fused_results[idx]["rrf_score"] += (1 / (self.rrf_k + rank))

            fused_results[idx]["bm25_score"] = (result["score"])

        # Sort by combined RRF score
        results = sorted(fused_results.values(), key=lambda x: x["rrf_score"], reverse=True)

        return results[:top_k]

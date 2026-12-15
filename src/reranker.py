
from typing import List, Dict
from sentence_transformers import CrossEncoder

'''
    Class for reranking retrieved documents based on query relevance using a BGE cross-encoder.
'''
class BGEReranker:

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str = "cpu"):
        self.model = CrossEncoder(model_name, device=device, max_length=512)


    '''
        Rerank retrieved documents based on query relevance.
        @param query: The user query to rerank documents against.
        @param documents: A list of dictionaries representing the retrieved documents.
        @param top_k: The number of top documents to return.
        @return: A list of dictionaries representing the reranked documents.
    '''
    def rerank(self, query: str, documents: List[Dict], top_k: int = 3) -> List[Dict]:
        if not documents or top_k <= 0:
            return []

        # Create query-document pairs
        pairs = [(query, doc["text"]) for doc in documents]

        # Predict relevance scores
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)

        # Attach reranking scores
        results = []

        for doc, score in zip(documents, scores):

            result = doc.copy()

            result["rerank_score"] = float(score)

            results.append(result)

        # Sort by reranking score
        results.sort(key=lambda x: x["rerank_score"], reverse=True)

        return results[:top_k]

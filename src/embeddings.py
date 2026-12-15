
import ollama
from typing import List

'''
    Class for generating embeddings using the Ollama API.
'''
class OllamaEmbeddings:
    '''
        Constructor for the OllamaEmbeddings class.
        @param model: The name of the Ollama model to use for generating embeddings. Default is "nomic-embed-text".
    '''
    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model

    '''
        Generate embeddings for a list of document chunks.
        @param texts: A list of strings, where each string is a document chunk to be
    '''
    def embed_documents(self, texts: List[str]) -> List[List[float]]:

        # Nomic recommends this prefix for documents
        inputs = [
            f"search_document: {text}"
            for text in texts
        ]

        response = ollama.embed(
            model=self.model,
            input=inputs
        )

        return response.embeddings

    '''
        Generate an embedding for a user query.
        @param query: A string representing the user query to be embedded.
    '''
    def embed_query(self, query: str) -> List[float]:
        """
        Generate an embedding for a user query.
        """

        # Nomic recommends this prefix for queries
        response = ollama.embed(
            model=self.model,
            input=f"search_query: {query}"
        )

        return response.embeddings[0]

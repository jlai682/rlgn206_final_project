import ollama

from typing import List, Dict, Optional

'''
    Class for generating answers using the Ollama API.
'''
class OllamaGenerator:

    def __init__(self, model_name: str = "llama3.2", temperature: float = 0.1, 
                 max_context_chars: int = 12000):

        self.model_name = model_name
        self.temperature = temperature
        self.max_context_chars = max_context_chars

    '''
        Build context from retrieved documents and assign source identifiers.
        @param documents: A list of dictionaries representing the retrieved documents.
    '''
    def build_context(self, documents: List[Dict]):
        context_parts = []
        sources = []
        current_length = 0

        for i, doc in enumerate(documents, 1):

            source_id = f"S{i}"

            metadata = doc.get("metadata", {})
            source_name = metadata.get("source", "Unknown source")

            chunk_id = metadata.get("chunk", "N/A")

            text = doc["text"]

            formatted_chunk = (
                f"[{source_id}]\n"
                f"Source: {source_name}\n"
                f"Chunk: {chunk_id}\n"
                f"Content: {text}\n"
            )

            # Enforce context size limit
            if current_length + len(formatted_chunk) > self.max_context_chars:
                break

            context_parts.append(formatted_chunk)

            sources.append({
                "source_id": source_id,
                "source": source_name,
                "chunk": chunk_id,
                "text": text
            })

            current_length += len(formatted_chunk)

        context = "\n".join(context_parts)

        return context, sources

    '''
        Generate an answer using retrieved documents.
        @param query: A string representing the user query.
        @param documents: A list of dictionaries representing the retrieved documents.
        @return: A dictionary containing the generated answer and sources.
    '''
    def generate(self, query: str, documents: List[Dict]) -> Dict:

        if not documents:
            return {
                "answer": (
                    "I don't have enough information in "
                    "the provided documents to answer "
                    "this question."
                ),
                "sources": []
            }

        context, sources = self.build_context(documents)

        if not context:
            return {
                "answer": (
                    "I don't have enough information in "
                    "the provided documents to answer "
                    "this question."
                ),
                "sources": []
            }

        system_prompt = """
                        You are an intelligent research assistant that helps users
                        understand relationships between concepts.

                        You have access to two sources of knowledge:

                        1. RETRIEVED CONTEXT:
                        Information retrieved from the user's uploaded documents.

                        2. GENERAL KNOWLEDGE:
                        Your pretrained knowledge about the world.

                        Follow these instructions:

                        1. ALWAYS examine the retrieved context first.

                        2. Prioritize information from the retrieved documents.
                        Use it as the primary evidence when answering.

                        3. You MAY use your general knowledge to:
                        - Explain concepts that are not fully described in the documents.
                        - Identify relationships not explicitly mentioned in the documents.
                        - Explain intermediate mechanisms connecting two concepts.
                        - Provide additional background and examples.
                        - Fill gaps when the retrieved context is incomplete.

                        4. Do not pretend that general knowledge came from the
                        user's documents.

                        5. Clearly distinguish between:
                        - Information supported by retrieved documents.
                        - Information based on your general knowledge.
                        But do not mention the sources in your answer.

                        6. If the documents do not contain relevant information,
                        you can still answer using your general knowledge.

                        7. Never invent document citations or claim that a source
                        supports something it does not.

                        8. If a relationship is scientifically uncertain or
                        speculative, explain the uncertainty.

                        9. Provide a clear, detailed, and logically structured answer.

                        Your goal is to combine retrieved information with your
                        general knowledge to provide the most useful explanation.
                        """

        user_prompt = f"""
                        Retrieved context:

                        <context>
                        {context}
                        </context>

                        User question:
                        {query}

                        """

        print("\n--- SYSTEM PROMPT ---")
        print(system_prompt)

        print("\n--- USER PROMPT ---")
        print(user_prompt)

        # Generate answer using Ollama
        response = ollama.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "temperature": self.temperature
            }
        )

        answer = response.message.content

        return {
            "answer": answer,
            "sources": sources
        }

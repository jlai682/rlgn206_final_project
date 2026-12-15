import os
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextIngestor:

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_file(self, file_path: str) -> str:

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        return text

    def clean_text(self, text: str) -> str:

        # Normalize whitespace
        text = text.replace("\r\n", "\n")
        text = text.replace("\t", " ")

        # Remove excessive blank lines
        lines = [line.strip() for line in text.splitlines()]

        cleaned_lines = [
            line for line in lines
            if line
        ]

        return "\n".join(cleaned_lines)

    def chunk_text(
        self,
        text: str,
        metadata: Dict
    ) -> List[Dict]:

        chunks = self.splitter.split_text(text)

        results = []

        for i, chunk in enumerate(chunks):

            results.append({
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk": i
                }
            })

        return results

    def ingest_directory(
        self,
        directory: str
    ) -> List[Dict]:

        documents = []

        directory = Path(directory)

        txt_files = list(directory.rglob("*.txt"))

        for file_path in txt_files:

            print(f"Processing: {file_path}")

            text = self.load_file(str(file_path))
            text = self.clean_text(text)

            if not text.strip():
                print(f"Skipping empty file: {file_path}")
                continue

            metadata = {
                "source": file_path.name,
                "path": str(file_path)
            }

            chunks = self.chunk_text(text, metadata)

            documents.extend(chunks)

        print(f"\nTotal files processed: {len(txt_files)}")
        print(f"Total chunks created: {len(documents)}")

        return documents
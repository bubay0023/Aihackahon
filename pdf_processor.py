# pdf_processor.py
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os
from typing import List

from config import CHUNK_SIZE, CHUNK_OVERLAP

def load_pdfs_from_folder(folder_path: str) -> List[Document]:
    """Loads all PDF documents from a specified folder."""
    all_documents = []
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
        return []

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            print(f"Loading PDF: {file_path}")
            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                # Add source metadata
                for doc in docs:
                    doc.metadata["source"] = filename
                all_documents.extend(docs)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    return all_documents

def split_documents(documents: List[Document]) -> List[Document]:
    """Splits documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

if __name__ == "__main__":
    # Example usage:
    from config import PDF_FOLDER_PATH
    # Create a dummy folder and PDF for testing if they don't exist
    if not os.path.exists(PDF_FOLDER_PATH):
        os.makedirs(PDF_FOLDER_PATH)
        print(f"Created dummy PDF folder: {PDF_FOLDER_PATH}")
        # You'll need a real PDF here for actual testing.
        # For a quick test, you can create a dummy text file
        # and then convert it to PDF manually or use a library like FPDF
        # For simplicity, I'll just print a message.
        print(f"Please place some PDF files in the '{PDF_FOLDER_PATH}' folder to test.")
    
    docs = load_pdfs_from_folder(PDF_FOLDER_PATH)
    if docs:
        chunks = split_documents(docs)
        print(f"First chunk example:\n{chunks[0].page_content[:200]}...")
        print(f"First chunk metadata: {chunks[0].metadata}")
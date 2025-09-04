# vector_store.py
import os
from typing import List

import chromadb
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL_NAME

def get_embedding_function() -> SentenceTransformerEmbeddings:
    """
    Initializes and returns the Sentence-Transformer embedding function.
    This function is responsible for converting text into numerical vectors.
    """
    print(f"Initializing embedding model: {EMBEDDING_MODEL_NAME}...")
    # SentenceTransformerEmbeddings automatically downloads the model if not present.
    return SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)

def get_vector_store(documents: List[Document] = None) -> Chroma:
    """
    Initializes or loads the ChromaDB vector store.
    If documents are provided, it will add them to the store during initial creation.
    If the store already exists, it loads it from the persistent directory.
    """
    embedding_function = get_embedding_function()

    # Create a ChromaDB client in persistent mode.
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection_name = "knowledge_base_collection"

    vectorstore_instance = None

    # Try to load existing collection
    try:
        # We try to get the collection first. If it exists and has content, we return it.
        # If it exists but is empty, we delete it to ensure a clean state for new additions.
        existing_collection = client.get_collection(name=collection_name)
        if existing_collection.count() > 0:
            print(f"Loaded existing ChromaDB collection '{collection_name}' from '{CHROMA_PERSIST_DIR}' with {existing_collection.count()} documents.")
            vectorstore_instance = Chroma(
                client=client,
                collection_name=collection_name,
                embedding_function=embedding_function,
                persist_directory=CHROMA_PERSIST_DIR
            )
        else:
            print(f"ChromaDB directory '{CHROMA_PERSIST_DIR}' exists, but collection '{collection_name}' is empty. Deleting to re-create or add documents.")
            client.delete_collection(name=collection_name)
            # Fall through to the creation logic below
    except Exception as e:
        print(f"ChromaDB collection '{collection_name}' not found or error accessing: {e}. Attempting to create a new one.")
        # Ensure the directory exists before creation
        if not os.path.exists(CHROMA_PERSIST_DIR):
            os.makedirs(CHROMA_PERSIST_DIR)

    # If no existing store was loaded successfully, create a new one
    if vectorstore_instance is None:
        print(f"Creating new ChromaDB collection '{collection_name}' at '{CHROMA_PERSIST_DIR}'.")
        
        # IMPORTANT: Use from_documents ONLY if documents are present.
        # Otherwise, initialize Chroma without documents, and add them later.
        if documents and len(documents) > 0:
            vectorstore_instance = Chroma.from_documents(
                documents=documents,
                embedding=embedding_function,
                persist_directory=CHROMA_PERSIST_DIR,
                collection_name=collection_name
            )
            print(f"Added {len(documents)} documents to ChromaDB during creation.")
        else:
            print("No documents provided for initial population. Creating an empty ChromaDB instance.")
            # To create an empty Chroma instance ready for additions, 
            # you need to instantiate Chroma and potentially perform a dummy add if needed 
            # to properly set up the collection with the embedding function.
            # However, LangChain's Chroma handles this gracefully when add_documents is called later.
            vectorstore_instance = Chroma(
                client=client,
                collection_name=collection_name, # Still provide the collection name
                embedding_function=embedding_function,
                persist_directory=CHROMA_PERSIST_DIR # Still provide persist_directory
            )
            print("ChromaDB instance initialized, ready to receive documents.")


    return vectorstore_instance

def add_documents_to_vector_store(documents: List[Document]):
    """
    Adds new documents to an already initialized ChromaDB vector store.
    This is useful for updating your knowledge base without rebuilding from scratch.
    """
    if not documents:
        print("No documents provided to add to the vector store.")
        return

    embedding_function = get_embedding_function()
    
    # Load the existing vector store
    # This will ensure the client connects to the existing persistent directory
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embedding_function,
        collection_name="knowledge_base_collection" # Ensure consistent name
    )
    
    print(f"Adding {len(documents)} new documents to existing ChromaDB collection...")
    # Use the add_documents method to append new chunks
    vectorstore.add_documents(documents)
    print(f"New documents added. Total count in store: {vectorstore._collection.count()}")

# Example usage if this script is run directly (for testing)
if __name__ == "__main__":
    from pdf_processor import load_pdfs_from_folder, split_documents
    from config import PDF_FOLDER_PATH

    print("--- Vector Store Test ---")
    
    # 1. Load PDFs and split into chunks
    print("\nStep 1: Loading and splitting dummy PDF content...")
    
    # Create a dummy PDF folder for testing if it doesn't exist
    if not os.path.exists(PDF_FOLDER_PATH):
        os.makedirs(PDF_FOLDER_PATH)
        # Create a dummy PDF file for testing
        dummy_pdf_path = os.path.join(PDF_FOLDER_PATH, "dummy_test.pdf")
        if not os.path.exists(dummy_pdf_path):
            try:
                from reportlab.pdfgen import canvas
                c = canvas.Canvas(dummy_pdf_path)
                c.drawString(100, 750, "This is a test document for the PDF Chatbot.")
                c.drawString(100, 730, "It contains some basic information about testing.")
                c.drawString(100, 710, "LangChain, ChromaDB, and Sentence Transformers are used here.")
                c.save()
                print(f"Created a dummy PDF at: {dummy_pdf_path}")
            except ImportError:
                print("reportlab not installed. Cannot create dummy PDF. Please install with: pip install reportlab")
                print(f"Please place some actual PDF files in '{PDF_FOLDER_PATH}' for testing.")
        else:
            print(f"Dummy PDF already exists at: {dummy_pdf_path}")
    else:
        print(f"Using existing PDF folder: {PDF_FOLDER_PATH}")
    
    # Load documents from the specified folder
    docs = load_pdfs_from_folder(PDF_FOLDER_PATH)
    
    # Only proceed if documents were loaded
    if docs:
        chunks = split_documents(docs)
    else:
        chunks = []
        print("No PDF documents to process. Vector store might be empty for tests.")

    # 2. Initialize/Load Vector Store (and add documents if new)
    print("\nStep 2: Initializing/Loading ChromaDB vector store...")
    # Always get the vector store first. It will be empty if no PDFs or existing data.
    vector_store = get_vector_store() 
    
    # If the store is indeed empty AND we have chunks, add them.
    if vector_store._collection.count() == 0 and chunks:
        print("Vector store is empty and new documents are available. Adding them now...")
        add_documents_to_vector_store(chunks)
        # Re-get the vector store to ensure its internal count is updated
        vector_store = get_vector_store()
    elif vector_store._collection.count() > 0:
        print(f"Vector store already contains {vector_store._collection.count()} documents. Skipping initial add.")
    else:
        print("No documents loaded and vector store is empty. Skipping initial add.")


    # 3. Perform a test query if there are documents
    if vector_store._collection.count() > 0:
        print("\nStep 3: Performing a test query:")
        # Ensure the embedding function is loaded for the test query
        query_embedding_function = get_embedding_function()
        query_text = "What is this document about?"
        # Embed the query text using the same embedding function
        query_vector = query_embedding_function.embed_query(query_text)

        # Use the vector store's underlying collection for a direct query with embeddings
        # This bypasses LangChain's similarity_search if you want to use raw embeddings
        # For a LangChain integrated query, similarity_search is preferred.
        # results = vector_store.similarity_search(query_text, k=1) 
        
        # Using similarity_search with text directly is generally easier with LangChain
        results = vector_store.similarity_search(query_text, k=1)

        if results:
            print("\nTest Query Result:")
            print(f"Content: {results[0].page_content[:150]}...")
            print(f"Source: {results[0].metadata.get('source', 'N/A')}, Page: {results[0].metadata.get('page', 'N/A')}")
        else:
            print("No results found for test query.")
    else:
        print("Vector store is empty, cannot perform a test query.")
    
    # 4. Demonstrate adding new documents to an existing store
    print("\nStep 4: Demonstrating adding new documents (after initial setup)...")
    new_dummy_docs = [
        Document(page_content="This is a newly added piece of information.", metadata={"source": "new_doc.txt", "page": 1}),
        Document(page_content="Another fresh piece of knowledge to append.", metadata={"source": "new_doc.txt", "page": 2})
    ]
    new_chunks = split_documents(new_dummy_docs)
    add_documents_to_vector_store(new_chunks)

    print("\nVector store test complete.")
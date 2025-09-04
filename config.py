# config.py
import os

# Google Gemini API Key
# Make sure to set this as an environment variable
# If you don't have one, get it from Google AI Studio: https://aistudio.google.com/
GEMINI_API_KEY = ""#os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

# Paths
PDF_FOLDER_PATH = "./my_knowledge_pdfs"
CHROMA_PERSIST_DIR = "./chroma_db_storage"

# Embedding Model
# This is a good choice, or you could use 'all-MiniLM-L6-v2' for a smaller model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" # Using a readily available small model for faster demo

# Chunking parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

GEMINI_LLM_MODEL = "models/gemini-pro"  # Use the latest Gemini model for better performance
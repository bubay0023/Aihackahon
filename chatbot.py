# chatbot.py
import os
from typing import Tuple, List

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# Import configuration settings
from config import GEMINI_API_KEY, PDF_FOLDER_PATH, GEMINI_LLM_MODEL

# Import functions from your other modules
from pdf_processor import load_pdfs_from_folder, split_documents
from vector_store import get_vector_store, add_documents_to_vector_store

class PDFChatbot:
    """
    A RAG (Retrieval-Augmented Generation) chatbot that answers questions
    based on knowledge extracted from PDF documents stored locally.
    """
    def __init__(self, pdf_folder_path: str):
        self.pdf_folder_path = pdf_folder_path
        self.vector_store = None
        self.retriever = None
        self.qa_chain = None
        self._initialize_chatbot()

    def _initialize_chatbot(self):
        """
        Initializes the entire RAG pipeline:
        1. Loads and processes PDFs (if the vector store is empty).
        2. Sets up the ChromaDB vector store.
        3. Initializes the Gemini LLM.
        4. Creates the LangChain RetrievalQA chain.
        """
        print("--- Initializing Chatbot ---")
        
        # 1. Initialize Vector Store (and potentially populate it)
        # Always get the vector store first. It will be empty if no PDFs or existing data.
        self.vector_store = get_vector_store()

        # If the vector store is empty, proceed to load and process PDFs
        if self.vector_store._collection.count() == 0:
            print(f"Vector store is empty or new. Processing PDFs from '{self.pdf_folder_path}'...")
            documents = load_pdfs_from_folder(self.pdf_folder_path)
            
            if not documents:
                print("No PDF documents found or loaded. Chatbot will have no knowledge base.")
                print("Please place PDF files in the specified folder and restart.")
                # We still initialize the vector store here to ensure `self.vector_store` is set
                # to a valid (even if empty) Chroma object, preventing downstream None errors.
                self.vector_store = get_vector_store() 
                return # Exit if no documents were found
            
            chunks = split_documents(documents)
            # Add the new chunks to the now-initialized (possibly empty) vector store
            add_documents_to_vector_store(chunks) 
            # Re-get the vector store to ensure its internal count and state are updated
            self.vector_store = get_vector_store()
            print(f"Vector store populated with {self.vector_store._collection.count()} chunks.")
        else:
            print(f"Vector store already contains {self.vector_store._collection.count()} chunks. Skipping initial PDF processing.")
            # Optional: Implement logic here to check for *new* PDFs and add them
            # For simplicity, this example assumes PDFs are added once or managed manually.
            # You could add a function like `check_for_new_pdfs_and_add()` here.

        # Ensure vector_store is ready before proceeding to retriever/LLM setup
        # If no documents were loaded and the vector store is still empty, exit initialization
        if self.vector_store is None or self.vector_store._collection.count() == 0:
            print("Chatbot initialization failed: Vector store is not ready (no documents to query).")
            return

        # 2. Initialize Retriever
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 5}) 
        print(f"Retriever initialized (fetching top {self.retriever.search_kwargs['k']} documents).")

        # 3. Initialize Gemini LLM
        llm = ChatGoogleGenerativeAI(model=GEMINI_LLM_MODEL, google_api_key=GEMINI_API_KEY, temperature=0.1)
        print(f"Gemini LLM '{GEMINI_LLM_MODEL}' initialized.")

        # 4. Define Prompt Template
        prompt_template = """
        You are a helpful AI assistant. Your primary goal is to answer questions
        accurately based *only* on the provided context.

        If the answer cannot be found in the context, explicitly state:
        "I cannot find the answer to that question in the provided documents."
        Do not make up information. Keep answers concise and to the point.

        Context:
        {context}

        Question: {question}

        Answer:
        """
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )
        print("Prompt template defined.")

        # 5. Create RetrievalQA Chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff", 
            retriever=self.retriever,
            return_source_documents=True, 
            chain_type_kwargs={"prompt": PROMPT}
        )
        print("RetrievalQA chain created successfully.")
        print("--- Chatbot Ready ---")

    def ask(self, question: str) -> Tuple[str, List[Document]]:
        """
        Asks a question to the chatbot and returns the generated answer
        and the source documents used.
        """
        if not self.qa_chain:
            print("Chatbot is not fully initialized. Please check previous logs for errors.")
            return "Chatbot is not ready to answer questions.", []
        
        print(f"\n>>>> You: {question}")
        try:
            response = self.qa_chain.invoke({"query": question})
            
            answer = response.get("result", "No answer generated.")
            source_documents = response.get("source_documents", [])

            print(f">>>> AI: {answer}")
            if source_documents:
                print("\nSources Used:")
                for doc in source_documents:
                    source_name = doc.metadata.get('source', 'Unknown Source')
                    page_number = doc.metadata.get('page', 'N/A')
                    print(f"- File: {source_name}, Page: {page_number}")
            else:
                print("No specific sources were used for this answer (or none retrieved).")
            
            return answer, source_documents
        except Exception as e:
            print(f"An error occurred while processing your question: {e}")
            return "An error occurred. Please try again.", []

    def run(self):
        """Starts an interactive command-line chat session with the chatbot."""
        print("\n--- Chatbot Interactive Session ---")
        print("Type your questions below. Type 'exit' or 'quit' to end the session.")
        
        while True:
            user_input = input("Your Question: ").strip()
            
            if user_input.lower() in ["exit", "quit"]:
                print("Exiting chatbot. Goodbye!")
                break
            
            if not user_input:
                print("Please enter a question.")
                continue

            self.ask(user_input)

# Main execution block
if __name__ == "__main__":
    if not os.path.exists(PDF_FOLDER_PATH):
        os.makedirs(PDF_FOLDER_PATH)
        print(f"\n--- IMPORTANT ---")
        print(f"The folder '{PDF_FOLDER_PATH}' was created.")
        print("Please place your PDF documents into this folder.")
        print("Then, run this script again to start the chatbot.")
        print("-----------------\n")
    else:
        chatbot = PDFChatbot(pdf_folder_path=PDF_FOLDER_PATH)
        
        if chatbot.qa_chain: 
            chatbot.run()
        else:
            print("Chatbot could not be initialized due to errors. Please review the logs above.")
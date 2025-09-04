# chatbot.py
import os
from typing import Tuple, List
from openrouter import OpenRouterLLM
# Import ChatOpenAI for connecting to OpenAI-compatible API endpoints
from langchain_openai import ChatOpenAI 
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# Import configuration settings
# Note: GEMINI_API_KEY is commented out in config.py for self-hosted LLM setup
from config import PDF_FOLDER_PATH
                   
LLM_API_URL = "https://openrouter.ai/api/v1/chat/completions"
LLM_API_KEY = ""
LLM_MODEL_NAME = "deepseek/deepseek-r1-0528:free"

# Import functions from your other modules
from pdf_processor import load_pdfs_from_folder, split_documents
from vector_store import get_vector_store, add_documents_to_vector_store

class PDFChatbot:
    """
    A RAG (Retrieval-Augmented Generation) chatbot that answers questions
    based on knowledge extracted from PDF documents stored locally.
    Uses a self-hosted LLM.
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
        3. Initializes the self-hosted LLM (using ChatOpenAI).
        4. Creates the LangChain RetrievalQA chain.
        """
        print("--- Initializing Chatbot ---")
        
        # 1. Initialize Vector Store (and potentially populate it)
        self.vector_store = get_vector_store()

        if self.vector_store._collection.count() == 0:
            print(f"Vector store is empty or new. Processing PDFs from '{self.pdf_folder_path}'...")
            documents = load_pdfs_from_folder(self.pdf_folder_path)
            
            if not documents:
                print("No PDF documents found or loaded. Chatbot will have no knowledge base.")
                print("Please place PDF files in the specified folder and restart.")
                self.vector_store = get_vector_store() 
                return 
            
            chunks = split_documents(documents)
            add_documents_to_vector_store(chunks) 
            self.vector_store = get_vector_store()
            print(f"Vector store populated with {self.vector_store._collection.count()} chunks.")
        else:
            print(f"Vector store already contains {self.vector_store._collection.count()} chunks. Skipping initial PDF processing.")

        if self.vector_store is None or self.vector_store._collection.count() == 0:
            print("Chatbot initialization failed: Vector store is not ready (no documents to query).")
            return

        # 2. Initialize Retriever
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 10}) 
        print(f"Retriever initialized (fetching top {self.retriever.search_kwargs['k']} documents).")

        # 3. Initialize Self-Hosted LLM using ChatOpenAI
        print(f"Initializing self-hosted LLM '{LLM_MODEL_NAME}' from '{LLM_API_URL}'...")
        # llm = ChatOpenAI(
        #     model_name=LLM_MODEL_NAME,
        #     openai_api_base=LLM_API_URL, # Base URL for your self-hosted LLM
        #     openai_api_key=LLM_API_KEY if LLM_API_KEY else "sk-no-key-required", # Pass key if required, else dummy
        #     temperature=0.1
        # )
        llm = OpenRouterLLM(
            api_key=LLM_API_KEY,
            model="deepseek/deepseek-r1-0528:free"  # Or another available model
        )
        print(f"Self-hosted LLM '{LLM_MODEL_NAME}' initialized.")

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

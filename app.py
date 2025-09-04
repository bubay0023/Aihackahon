import streamlit as st
import os
import tempfile
from tenacity import retry, wait_random_exponential, stop_after_attempt, retry_if_exception_type
from openai import RateLimitError as OpenAIRateLimitError
from langchain_openai import OpenAIEmbeddings, ChatOpenAI, AzureChatOpenAI,AzureOpenAIEmbeddings
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage
import dotenv
dotenv.load_dotenv()

# --- Environment Variables (Important for deployment) ---
# Use Streamlit secrets for secure key management
# if "OPENAI_API_KEY" not in st.secrets:
#     st.error("Please add your OpenAI API key to the Streamlit secrets.")
#     st.stop()
# os.getenv("OPENAI_API_KEY") = st.secrets["OPENAI_API_KEY"]

# --- Streamlit UI Configuration ---
st.set_page_config(
    page_title="The Logic chain - Chat with your PDF",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.title("📄 The Logic chain - Chat with your PDF")
st.markdown("Upload a PDF and ask questions about its content.")

# --- Session State Management ---
if "vector_store_ready" not in st.session_state:
    st.session_state.vector_store_ready = False
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

@retry(
    wait=wait_random_exponential(min=1, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception_type(OpenAIRateLimitError)
)
def embed_with_retries(embeddings, chunks):
    """Function to perform embedding with retries."""
    return embeddings.embed_documents(chunks)
# --- Functions for RAG Pipeline ---
@st.cache_resource
def get_vector_store(file_path):
    """Initializes and returns a ChromaDB vector store for the document."""
    with st.spinner("Processing PDF..."):
        # Load PDF document
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        # Create embeddings and store in ChromaDB
        embeddings = AzureOpenAIEmbeddings(
                model="text-embedding-3-large",         # base model name
                deployment="text-embedding-3-large",   # your Azure deployment name
                api_key="",        # Azure OpenAI key
                azure_endpoint="https://fristaifoundry01.cognitiveservices.azure.com/",
                api_version="2024-12-01-preview"                # check your Azure resource version
                )
        vector_store = Chroma.from_documents(chunks, embeddings)
    return vector_store

def create_rag_chain():
    """Creates a LangChain RAG pipeline."""
    llm = AzureChatOpenAI(
        api_key="",     # Azure OpenAI Key
        azure_endpoint="https://bubay-mewfyz7m-eastus2.cognitiveservices.azure.com/",
        api_version="2025-01-01-preview",            # must match your Azure API version
        azure_deployment="gpt-4.1",      # your Azure deployment name (e.g. gpt-35-turbo)
        model="gpt-4.1"                 # base model name (optional but recommended)
        )
    prompt = ChatPromptTemplate.from_template("""
    You are an AI assistant for question-answering over a document.
    Your task is to answer the user's question based only on the provided context.
    If the context does not contain the answer, politely say that you don't have the information.
    
    Context:
    {context}
    
    Question:
    {input}
    """)
    
    # Create the document combining chain
    document_chain = create_stuff_documents_chain(llm, prompt)

    # Use the vector store as a retriever
    # retriever = st.session_state.vector_store.as_retriever()
    retriever = st.session_state.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={'k': 5, 'fetch_k': 20, 'lambda_mult': 1}
    )
    
    # Create the full retrieval chain
    rag_chain = create_retrieval_chain(retriever, document_chain)
    
    return rag_chain

# --- UI for File Upload and Processing ---
uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF",
    type="pdf",
    help="Upload a PDF file to enable the chat functionality. The file is processed and the chat interface will appear."
)

if uploaded_file:
    # Use a temporary file to save the uploaded PDF
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    # Check if a new file has been uploaded or if the vector store needs to be re-initialized
    if st.session_state.get("last_uploaded_file") != uploaded_file.name:
        st.session_state.vector_store = get_vector_store(tmp_file_path)
        st.session_state.vector_store_ready = True
        st.session_state.conversation_history = []
        st.session_state.last_uploaded_file = uploaded_file.name
        
    st.success("PDF processed successfully! You can now ask questions.")

    # --- Chat Interface ---
    for message in st.session_state.conversation_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    if prompt := st.chat_input("Ask a question about your document..."):
        st.session_state.conversation_history.append(HumanMessage(content=prompt))

        with st.chat_message("user"):
            st.markdown(prompt)

        # Create the RAG chain and get the response
        rag_chain = create_rag_chain()
        with st.spinner("Thinking..."):
            response = rag_chain.invoke({"input": prompt})

        # Display the response
        with st.chat_message("assistant"):
            st.markdown(response["answer"])
            # Display source documents
            with st.expander("Show Sources"):
                for i, doc in enumerate(response["context"]):
                    st.markdown(f"**Source {i+1}**")
                    st.text(doc.page_content)

        st.session_state.conversation_history.append(AIMessage(content=response["answer"]))

else:
    st.info("Please upload a PDF file to begin.")

# from langchain.vectorstores import Chroma
# from langchain.embeddings import HuggingFaceEmbeddings  # or OllamaEmbeddings if used earlier
# from langchain.chains import RetrievalQA
# from openrouter import OpenRouterLLM  # Assuming you have the OpenRouterLLM class defined as in your previous code

# # Load your vectorstore
# vectorstore = Chroma(
#     persist_directory="./my_knowledge_pdfs",  # Replace with your path
#     embedding_function=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# )

# # Initialize OpenRouterLLM
# llm = OpenRouterLLM(
#     api_key="",
#     model="deepseek/deepseek-r1-0528:free"  # Or another available model
# )

# # Create QA chain
# qa_chain = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
#     return_source_documents=True
# )

# # Ask a question
# query = "how to call mist api"
# result = qa_chain({"query": query})

# print("Answer:", result["result"])



from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import requests

loader = PyPDFLoader("/home/bubay/Desktop/rag-genAi-scource/my_knowledge_pdfs/test.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)


print(texts[1])

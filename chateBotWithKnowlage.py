import os
import chromadb
from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace
from langchain.chains import RetrievalQA
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
import dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain.embeddings import OllamaEmbeddings
dotenv.load_dotenv()




#client = chromadb.PersistentClient(path="KnowledgeDb")
client = chromadb.HttpClient(host='127.0.0.1', port=5000)
#collection = client.create_collection(name="my_collection_Ollama")

# loader = PyPDFLoader("/home/bubay/Desktop/rag-genAi-scource/my_knowledge_pdfs/test.pdf")
# documents = loader.load()

# text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
# texts = text_splitter.split_documents(documents)
#embeddings = OllamaEmbeddings(model="nomic-embed-text")
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(embedding_function=embeddings,collection_name="my_collection_Ollama",client=client)
#vectorstore.add_documents(texts)


#collection = client.get_collection("my_collection")


retriever = vectorstore.as_retriever(search_kwargs={"k": 5}) 

prompt_template = """
        You are a helpful AI assistant. Your primary goal is to answer questions
        accurately based *only* on the provided context.

        If the answer cannot be found in the context, explicitly state:
        "I cannot find the answer to that question in the provided documents."
        Do not make up information. Keep answers concise and to the point.

        Context: {context}

        Question: {question}

        Answer:
        """
PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

llm = HuggingFaceEndpoint( 
    repo_id = "openai/gpt-oss-120b", # "Qwen/Qwen3-235B-A22B-Instruct-2507",
    task="text-generation",
    temperature=0.7,
    )

model = ChatHuggingFace(llm = llm)


# model = ChatOpenAI(
#     model= "microsoft/mai-ds-r1:free",   #"deepseek/deepseek-chat-v3-0324:free",   #"moonshotai/kimi-k2:free", # 
#     openai_api_base="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY")
#     )

# model = ChatOpenAI(
#     model= "gpt-4o" ,
#     openai_api_base="https://api.chatanywhere.org/v1",
#     api_key=os.getenv("OPENAI_API_KEY")
#     )

# #model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))
# Create the RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=model,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)


def ask(question: str) -> None:
    """
    Asks a question to the chatbot and prints the generated answer.
    """
    print(f"\n>>>> You: {question}")
    try:
        response = qa_chain.invoke({"query": question})
        answer = response.get("result", "No answer generated.")
        print(f">>>> AI: {answer}")
    except Exception as e:
        print(f"Error: {e}")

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

    ask(user_input)



# def apicall(question):
#     try:
#         response = qa_chain.invoke({"query": question})
#         answer = response.get("result", "No answer generated.")
#         return answer
#     except Exception as e:
#         return f"Error: {e}"
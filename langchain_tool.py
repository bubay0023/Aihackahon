from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace
import requests
import os
from langchain_openai import ChatOpenAI
import dotenv
dotenv.load_dotenv()


llm = HuggingFaceEndpoint( 
    repo_id = "openai/gpt-oss-120b", # "Qwen/Qwen3-235B-A22B-Instruct-2507",
    task="text-generation",
    temperature=0.7
    )

#model = ChatHuggingFace(llm = llm)
model = ChatOpenAI(
    model= "gpt-3.5-turbo", #"gpt-4o" ,
    openai_api_base="https://api.chatanywhere.org/v1",
    api_key=os.getenv("OPENAI_API_KEY")
    )

@tool
def multiply(a:int , b: int) -> int:
    """Given 2 numbers a and b this tool return their product"""
    return a * b


llm_with_tool = model.bind_tools([multiply])


query = HumanMessage("What is the multiplication of 3 and 5000?")


messages = [query]

result = llm_with_tool.invoke(messages)
messages.append(result)


tool_result = multiply.invoke(result.tool_calls[0])

messages.append(tool_result)

print(llm_with_tool.invoke(messages).content)

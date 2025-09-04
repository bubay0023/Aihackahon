from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace
from langchain.schema.runnable import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
import dotenv
import os

dotenv.load_dotenv()



model1 = ChatOpenAI(
    model= "deepseek/deepseek-chat-v3-0324:free",   #"moonshotai/kimi-k2:free", # "microsoft/mai-ds-r1:free"
    openai_api_base="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
    )


llm = HuggingFaceEndpoint( 
    repo_id = "openai/gpt-oss-120b", # "Qwen/Qwen3-235B-A22B-Instruct-2507",
    task="text-generation",
    temperature=0.7,
    )

model2 = ChatHuggingFace(llm = llm)


model3 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))
parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="give the sentiment of the feedback")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template = 'Classify the sentiment of the following feedback text into positive or negative \n {feedback} \n {format_instructions}',
    input_variables = ["feedback"],
    partial_variables = {'format_instructions': parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template="Write an appropriate response to the positive feedback: \n {feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to the negative feedback: \n {feedback}',
    input_variables=["feedback"]
)

classify_chain = prompt1 | model1 | parser2

response_chain = RunnableBranch(
    (lambda x:x.sentiment == "positive", prompt2 | model2 | parser),
    (lambda x:x.sentiment == "negative", prompt3 | model2 | parser),
    RunnableLambda(lambda x: "could not determine sentiment")
    )

chain = classify_chain | response_chain

result = chain.invoke({'feedback': 'I hate this new features of this product, it has made my life so much difficult.'})

print(result)  


#chain.get_graph().print_ascii()
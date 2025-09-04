from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import dotenv
import os

dotenv.load_dotenv()

model = ChatOpenAI(
    model= "microsoft/mai-ds-r1:free",   
    openai_api_base="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.7)

#model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))


prompt1  = PromptTemplate(
    template =  'Generate a details report about {topic}',
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template = 'Generate a 5 pointer summary from the following text \n {text}',
    input_variables = ["text"]
)
parser = StrOutputParser()
chain = prompt1 | model |parser | prompt2 | model | parser

result = chain.invoke({'topic': 'Unemployment in india'})

print(result)

#chain.get_graph().print_ascii()
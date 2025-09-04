from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

import dotenv
import os

dotenv.load_dotenv()


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))


prompt = PromptTemplate(
    template = 'Generate a 5 line of fact about {topic}',
    input_variables=["topic"]
)


parser = StrOutputParser()


chain =  prompt | model | parser

result = chain.invoke({'topic': 'cricket'})

print(result)

chain.get_graph().print_ascii()
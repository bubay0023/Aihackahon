from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence

import dotenv
import os

dotenv.load_dotenv()


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))




prompt = PromptTemplate(
    template = 'Tell me a joke about {topic}',
    input_variables=["topic"]
)

prompt1 = PromptTemplate(    
    template = "Explain the following joke : /n {text}",
    input_variables = ["text"])

parser = StrOutputParser()


chain = RunnableSequence( prompt, model, parser, prompt1, model, parser)

print(chain.invoke({'topic': 'AI'}))
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace
from langchain.schema.runnable import RunnableParallel
import dotenv
import os

dotenv.load_dotenv()

model1 = ChatOpenAI(
    model= "deepseek/deepseek-chat-v3-0324:free",   
    openai_api_base="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.7)


llm = HuggingFaceEndpoint( 
    repo_id = "Qwen/Qwen3-235B-A22B-Instruct-2507",
    task="text-generation",
    temperature=0.7,
    )

model2 = ChatHuggingFace(llm = llm)


model3 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))


prompt1 = PromptTemplate(
    template = 'Generate short and simple notes from the flowing text \n {text}',
    input_variables = ["text"]
)

prompt2 = PromptTemplate(
    template = 'Generate a 5 short questions and answers from the flowing text \n {text}',
    input_variables=["text"]
)
2507
prompt3 = PromptTemplate(
    template = 'marge the provided notes and questions into a single document \n {notes} \n {questions}',
    input_variables=["notes", "questions"]
)

perser = StrOutputParser()

parallel_chain = RunnableParallel(
    {
        "notes": prompt1 | model1 | perser,
        "questions": prompt2 | model2 |perser
    }
)

mearge_chain = prompt3 | model3 |perser

chain = parallel_chain | mearge_chain

text = """
In machine learning, support vector machines (SVMs, also support vector networks[1]) are supervised max-margin models with associated learning algorithms that analyze data for classification and regression analysis. Developed at AT&T Bell Laboratories,[1][2] SVMs are one of the most studied models, being based on statistical learning frameworks of VC theory proposed by Vapnik (1982, 1995) and Chervonenkis (1974).

In addition to performing linear classification, SVMs can efficiently perform non-linear classification using the kernel trick, representing the data only through a set of pairwise similarity comparisons between the original data points using a kernel function, which transforms them into coordinates in a higher-dimensional feature space. Thus, SVMs use the kernel trick to implicitly map their inputs into high-dimensional feature spaces, where linear classification can be performed.[3] Being max-margin models, SVMs are resilient to noisy data (e.g., misclassified examples). SVMs can also be used for regression tasks, where the objective becomes 
ϵ
{\displaystyle \epsilon }-sensitive.

The support vector clustering[4] algorithm, created by Hava Siegelmann and Vladimir Vapnik, applies the statistics of support vectors, developed in the support vector machines algorithm, to categorize unlabeled data.[citation needed] These data sets require unsupervised learning approaches, which attempt to find natural clustering of the data into groups, and then to map new data according to these clusters.

The popularity of SVMs is likely due to their amenability to theoretical analysis, and their flexibility in being applied to a wide variety of tasks, including structured prediction problems. It is not clear that SVMs have better predictive performance than other linear models, such as logistic regression and linear regression.[5]
"""


result = chain.invoke({'text': text })

print(result)  


chain.get_graph().print_ascii()
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
import requests
import os
from langchain_openai import ChatOpenAI
import dotenv
from langchain_core.tools import InjectedToolArg
from langchain.agents import initialize_agent, AgentType ,create_react_agent, AgentExecutor
from langchain import hub
from typing import Annotated
import json
dotenv.load_dotenv()


@tool
def get_currency_factor(base_currency: str, target_currency: str) -> float:
    """
    This function fetches the currency conversion factor between base currency and target currency
    """
    url = f"https://v6.exchangerate-api.com/v6/c754eab14ffab33112e380ca/pair/{base_currency}/{target_currency}"

    response = requests.get(url)

    return response.json().get("conversion_rate", 0.0)

@tool
def convert(base_currency_value: int, conversion_rate: Annotated[float, InjectedToolArg]) -> float:
    """This function converts the base currency value to the target currency using the conversion rate."""
    return base_currency_value * conversion_rate


llm = ChatOpenAI(
    model= "gpt-3.5-turbo", #"gpt-4o" ,
    openai_api_base="https://api.chatanywhere.org/v1",
    api_key=os.getenv("OPENAI_API_KEY")
    )


# llm_with_tools = llm.bind_tools([get_currency_factor, convert])

# messages = [HumanMessage('What is the conversion factor between USD and INR, and based on that can you convert 10 usd to inr')]


# ai_message = llm_with_tools.invoke(messages)

# messages.append(ai_message)

# for tool_call in ai_message.tool_calls:

#     if tool_call["name"] == "get_currency_factor":
#         tool_message1 = get_currency_factor.invoke(tool_call)
#         conversion_rate = json.loads(tool_message1.content)["conversion_rate"]
#         messages.append(tool_message1)

#     if tool_call["name"] == "convert":
#         tool_call['args']['conversion_rate'] = conversion_rate
#         tool_message2 = convert.invoke(tool_call)
#         messages.append(tool_message2)


# result = llm_with_tools.invoke(messages)
prompt = hub.pull("hwchase17/react") 
agent = create_react_agent(
    llm=llm,
    tools=[get_currency_factor, convert],
    prompt=prompt
)

agent_executor = initialize_agent(
    tools=[get_currency_factor, convert],
    llm=llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,  # using ReAct pattern
    verbose=True  # shows internal thinking
)


# --- Step 6: Run the Agent ---
user_query = "What is the conversion factor between GBP and INR, and based on that can you convert 10 GBP to INR?"

#response = agent_executor.invoke({"input": user_query})
# print(result.content)
# agent_executor = AgentExecutor(
#     agent=agent,
#     tools=[get_currency_factor, convert],
#     verbose=True
# )
#print(get_currency_factor.invoke({'base_currency':'USD','target_currency':'INR'}))
response = agent_executor.invoke({"input": user_query})
print(response)
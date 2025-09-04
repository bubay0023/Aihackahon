from openai import OpenAI

client = OpenAI(
    # defaults to os.environ.get("OPENAI_API_KEY")
    api_key="",
    # base_url="https://api.chatanywhere.tech/v1"
    base_url="https://api.chatanywhere.org/v1"
)

messages = [{'role': 'user','content': 'which open ai model you are using?'},]

model= "deepseek-r1"#"gpt-3.5-turbo" #"gpt-4o" #
completion = client.chat.completions.create(model=model, messages=messages)
print(completion.choices[0].message.content)
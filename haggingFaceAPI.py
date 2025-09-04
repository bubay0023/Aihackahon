# import os
# from openai import OpenAI
# import dotenv
# dotenv.load_dotenv()

# client = OpenAI(
#     base_url="https://router.huggingface.co/v1",
#     api_key="" #os.getenv("HF_TOKEN"),
# )


# completion = client.chat.completions.create(
#     model="meta-llama/Llama-3.1-8B-Instruct:cerebras",
#     messages=[
#         {
#             "role": "user",
#             "content": "What is the capital of France?"
#         }
#     ],
# )

# print(completion.choices[0].message)


import os
from huggingface_hub import InferenceClient


client = InferenceClient(
    provider="auto",
    api_key= ""
)

output = client.automatic_speech_recognition("output.wav", model="openai/whisper-large-v3")

print(output)

with open("transcription.txt", "w") as f:
    f.write(str(output.text))
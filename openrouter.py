from langchain.llms.base import LLM
from typing import Optional, List
import requests

class OpenRouterLLM(LLM):
    api_key: str
    model: str = "deepseek/deepseek-r1-0528:free"  # You can change this to mistral etc.
    temperature: float = 0.3

    @property
    def _llm_type(self) -> str:
        return "openrouter-llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}"
        }

        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature
        }

        response = requests.post("https://openrouter.ai/api/v1/chat/completions", json=data, headers=headers)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

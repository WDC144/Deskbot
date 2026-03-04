from __future__ import annotations

import json
from dataclasses import dataclass

import requests


@dataclass
class CosmosReply:
    mode: str
    subtitle: str
    text: str


class CosmosVLLMClient:
    """
    Calls local vLLM OpenAI-compatible server (Docker mapped: host 8001 -> container 8000).
    """
    def __init__(self, base_url: str = "http://localhost:8001", model: str = "nvidia/Cosmos-Reason2-2B", timeout_s: int = 90):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def generate_json(self, system: str, user: str, temperature: float = 0.7) -> CosmosReply:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        r = requests.post(url, json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"]["content"].strip()

        # Strict JSON only (we'll catch exceptions in server.py)
        obj = json.loads(content)

        return CosmosReply(
            mode=str(obj.get("mode", "neutral")),
            subtitle=str(obj.get("subtitle", "")),
            text=str(obj.get("text", "")),
        )
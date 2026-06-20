"""Ollama client for Phi-3 Mini on the edge device.

Setup on the edge box:  ollama pull phi3:mini
Falls back to a transparent error string if Ollama is unreachable — callers
(QueryPipeline) then use rule-based answers (DECISIONS #7).
"""

from __future__ import annotations

import requests

from .prompts import SYSTEM_PROMPT


class SLMClient:
    def __init__(self, base_url: str = "http://localhost:11434",
                 model: str = "phi3:mini", max_tokens: int = 200,
                 temperature: float = 0.3, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str | None:
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "system": system,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": self.max_tokens,
                                "temperature": self.temperature},
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except requests.RequestException:
            return None

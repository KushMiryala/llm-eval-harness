"""Model providers. A provider is any callable str -> str.

Real providers use only the standard library so the harness has no
dependencies. A provider that talks to an API reporting token usage sets
``last_usage = {"input": int, "output": int}`` on itself after each call; the
runner uses it for cost tracking and falls back to an estimate otherwise.
"""
import json
import os
import urllib.request


def echo(prompt: str) -> str:
    return prompt


def make_lookup(table: dict[str, str]):
    def provider(prompt: str) -> str:
        return table.get(prompt, "")
    return provider


def openai_compatible(model: str, base_url: str = "https://api.openai.com/v1", api_key_env: str = "OPENAI_API_KEY"):
    """Any OpenAI-compatible chat completions endpoint."""
    def provider(prompt: str) -> str:
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}).encode()
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[api_key_env]},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.load(resp)
        usage = payload.get("usage") or {}
        provider.last_usage = {
            "input": usage.get("prompt_tokens"),
            "output": usage.get("completion_tokens"),
        }
        return payload["choices"][0]["message"]["content"]
    provider.last_usage = None
    return provider

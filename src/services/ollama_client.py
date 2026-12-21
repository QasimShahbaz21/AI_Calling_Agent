"""Send messages to an Ollama server and get JSON back."""

import asyncio
import json
import logging

import httpx

logger = logging.getLogger(__name__)
REPLY_TIMEOUT = 35
WARM_UP_TIMEOUT = 120
# The LLM brain's instructions are about 4,200 tokens, so leave room for the conversation and the reply.
NUM_CTX = 8192


class OllamaClient:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url
        self.model = model
        self._needs_qwen_framing: bool | None = None  # Unknown until the first request.
        self._thinking: bool | str = False

    async def ask_json(self, messages: list[dict], schema: dict, max_tokens: int = 300) -> dict:
        """Return the model's answer as a dictionary with the schema's required keys."""
        data = await self._send(messages, schema, max_tokens=max_tokens, timeout=REPLY_TIMEOUT)
        if data.get("done_reason") == "length":
            raise ValueError("Ollama cut off the reply before completion")
        content = data["response"] if self._needs_qwen_framing else data["message"]["content"]
        result = json.loads(content)
        if not isinstance(result, dict) or set(result) != set(schema["required"]):
            raise ValueError("Ollama returned JSON with the wrong keys")
        logger.info("Ollama wrote %s tokens in %.2fs", data.get("eval_count"), data.get("eval_duration", 0) / 1e9)
        return result

    async def warm_up(self, messages: list[dict], schema: dict) -> None:
        """Load the model before the caller speaks. A failure only makes the first reply slower."""
        try:
            await self._send(messages, schema, max_tokens=1, timeout=WARM_UP_TIMEOUT)
            logger.info("Ollama model loaded and instructions cached")
        except (httpx.HTTPError, OSError, TimeoutError) as error:
            logger.warning("Ollama warm-up failed: %s", error)

    async def _send(self, messages: list[dict], schema: dict, *, max_tokens: int, timeout: int) -> dict:
        async with asyncio.timeout(timeout), httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=4)) as client:
            if self._needs_qwen_framing is None:
                await self._read_model_details(client)
            request = {
                "model": self.model, "stream": False, "think": self._thinking,
                "keep_alive": "30m", "format": schema,
                # Keep num_ctx the same in every request; a change makes Ollama reload the model.
                "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": max_tokens},
            }
            if self._needs_qwen_framing:
                endpoint = "/api/generate"
                request |= {"prompt": render_qwen_messages(messages), "raw": True}
            else:
                endpoint = "/api/chat"
                request["messages"] = messages
            response = await client.post(self.base_url + endpoint, json=request)
            response.raise_for_status()
            return response.json()

    async def _read_model_details(self, client: httpx.AsyncClient) -> None:
        """Some imported Qwen models have no chat template, so this client must add it."""
        response = await client.post(f"{self.base_url}/api/show", json={"model": self.model})
        response.raise_for_status()
        info = response.json()
        family = info.get("details", {}).get("family")
        if family == "gptoss":
            self._thinking = "low"
        template = "".join(info.get("template", "").split())
        self._needs_qwen_framing = family == "qwen35" and template == "{{.Prompt}}"


def render_qwen_messages(messages: list[dict]) -> str:
    """Write the messages in Qwen's chat format, with thinking switched off."""
    parts = []
    for message in messages:
        if message["role"] not in {"system", "user", "assistant"}:
            raise ValueError("Unsupported conversation role")
        # Caller text must not be able to fake a role marker.
        content = message["content"].replace("<|", "< |")
        parts.append(f"<|im_start|>{message['role']}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)

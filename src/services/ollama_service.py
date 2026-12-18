"""Generate a spoken reply and per-call memory through the Ollama chat API."""

import asyncio
import json
import logging

import httpx

logger = logging.getLogger(__name__)
# Identity is not a model-selectable stage; the application skips that step.
STAGES = ["repayment", "proposal", "confirmation", "closing"]
OUTCOMES = [
    "ongoing", "promise_to_pay", "partial_payment_proposal", "unable_to_pay",
    "refused", "disputed", "already_paid_claimed", "wrong_person",
    "callback_requested", "human_requested", "ended", "unclear",
]
PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "amount": {"type": ["integer", "null"], "minimum": 0},
        "date_text": {"type": ["string", "null"]},
        "confirmed": {"type": "boolean"},
    },
    "required": ["amount", "date_text", "confirmed"],
    "additionalProperties": False,
}
SESSION_SCHEMA = {
    "type": "object",
    "properties": {
        "identity_confirmed": {"type": "boolean"},
        "stage": {"type": "string", "enum": STAGES},
        "proposal": PROPOSAL_SCHEMA,
        "clarification_count": {"type": "integer", "minimum": 0, "maximum": 3},
        "outcome": {"type": "string", "enum": OUTCOMES},
    },
    "required": ["identity_confirmed", "stage", "proposal", "clarification_count", "outcome"],
    "additionalProperties": False,
}
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "end_call": {"type": "boolean"},
        "session": SESSION_SCHEMA,
    },
    "required": ["text", "end_call", "session"],
    "additionalProperties": False,
}


def render_qwen_messages(messages: list[dict]) -> str:
    """Apply Qwen's text-only chat framing for a raw imported model."""
    parts = []
    for message in messages:
        role = message["role"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError("Unsupported conversation role")
        # Caller text must not introduce chat-template role delimiters.
        content = message["content"].replace("<|", "< |")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def validate_reply(result: dict) -> dict:
    """Reject malformed model control data before it reaches speech or state."""
    if not isinstance(result, dict) or set(result) != {"text", "end_call", "session"}:
        raise ValueError("Ollama returned an invalid reply object")
    if not isinstance(result["text"], str) or not result["text"].strip():
        raise ValueError("Ollama returned an empty spoken reply")
    if type(result["end_call"]) is not bool:
        raise ValueError("end_call must be a boolean")
    session = result["session"]
    if not isinstance(session, dict) or set(session) != set(SESSION_SCHEMA["required"]):
        raise ValueError("Ollama returned invalid call memory")
    if type(session["identity_confirmed"]) is not bool or session["stage"] not in STAGES:
        raise ValueError("Ollama returned an invalid identity or stage")
    count = session["clarification_count"]
    if type(count) is not int or not 0 <= count <= 3 or session["outcome"] not in OUTCOMES:
        raise ValueError("Ollama returned an invalid outcome or clarification count")
    proposal = session["proposal"]
    if not isinstance(proposal, dict) or set(proposal) != set(PROPOSAL_SCHEMA["required"]):
        raise ValueError("Ollama returned an invalid proposal")
    amount, date = proposal["amount"], proposal["date_text"]
    if amount is not None and (type(amount) is not int or amount < 0):
        raise ValueError("Ollama returned an invalid proposed amount")
    if date is not None and not isinstance(date, str):
        raise ValueError("Ollama returned an invalid proposed date")
    if type(proposal["confirmed"]) is not bool:
        raise ValueError("Ollama returned an invalid proposal confirmation")
    if result["end_call"] != (session["stage"] == "closing"):
        raise ValueError("Call closing flag and stage disagree")
    if proposal["confirmed"] and (amount is None or not date or session["outcome"] != "promise_to_pay"):
        raise ValueError("Confirmed promise is missing amount, date or outcome")
    if session["outcome"] == "promise_to_pay" and not proposal["confirmed"]:
        raise ValueError("Promise outcome requires a confirmed proposal")
    result["text"] = result["text"].strip()
    return result


class OllamaService:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url
        self.model = model
        self._raw_qwen: bool | None = None
        self._thinking: bool | str = False

    async def generate_reply(self, messages: list[dict]) -> dict:
        messages = [dict(message) for message in messages]
        messages[0]["content"] += (
            "\nOUTPUT JSON SCHEMA\n" + json.dumps(REPLY_SCHEMA, ensure_ascii=False)
            + "\nReturn exactly these keys: text, end_call, session. "
            "session must contain identity_confirmed, stage, proposal, clarification_count, outcome. "
            "proposal must contain amount, date_text, confirmed. Return the JSON object only."
        )
        payload = {
            "model": self.model, "messages": messages, "stream": False, "think": False,
            "format": REPLY_SCHEMA,
            "options": {
                "temperature": 0.2, "presence_penalty": 0,
                "num_ctx": 6144, "num_predict": 512,
            },
        }
        async with asyncio.timeout(35), httpx.AsyncClient(timeout=httpx.Timeout(30, connect=4)) as client:
            if self._raw_qwen is None:
                metadata = await client.post(f"{self.base_url}/api/show", json={"model": self.model})
                metadata.raise_for_status()
                info = metadata.json()
                if info.get("details", {}).get("family") == "gptoss":
                    self._thinking = "low"
                self._raw_qwen = (
                    info.get("details", {}).get("family") == "qwen35"
                    and "".join(info.get("template", "").split()) == "{{.Prompt}}"
                )
                if self._raw_qwen:
                    logger.info("Using Qwen chat framing for the imported model's raw prompt template")
            payload["think"] = self._thinking
            endpoint = "/api/chat"
            if self._raw_qwen:
                endpoint = "/api/generate"
                payload.pop("messages")
                payload.update(prompt=render_qwen_messages(messages), raw=True)
            response = await client.post(f"{self.base_url}{endpoint}", json=payload)
            response.raise_for_status()
        data = response.json()
        if data.get("done_reason") == "length":
            raise ValueError("Ollama cut off the reply before completion")
        content = data["response"] if self._raw_qwen else data["message"]["content"]
        result = validate_reply(json.loads(content))
        logger.info(
            "Reply generated, stage %s, outcome %s, evaluation %.2fs",
            result["session"]["stage"], result["session"]["outcome"],
            data.get("eval_duration", 0) / 1e9,
        )
        return result

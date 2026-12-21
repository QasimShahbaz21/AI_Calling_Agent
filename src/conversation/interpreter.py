"""Ask the LLM what the caller means, then check its work against the caller's words."""

import re
from typing import Protocol

from src.conversation.models import CallInfo, CallState, Intent, Understanding
from src.conversation.prompt import UNDERSTANDING_SCHEMA, build_prompt
from src.understanding.amounts import offered_amount
from src.understanding.days import mentioned_days, offered_day
from src.understanding.short_replies import agrees, asks_for_something, asks_question, asks_remaining, refuses_only_a_day, sounds_unsure

HISTORY_LENGTH = 8
PAYMENT_WORDS = re.compile(r"\d|\b(hazar|hazaar|thousand|lakh|rupay|rupees|ہزار|لاکھ|سو|روپے)\b", re.I)
URDU_LETTERS = re.compile(r"[\u0600-\u06ff]")
# A day that is not exact must still be about time, so a misheard phrase ("\u0644\u06af\u06d2 \u062f\u0646") is never saved.
VAGUE_DAY = re.compile(r"\u06c1\u0641\u062a\u06d2|\u0645\u06c1\u06cc\u0646\u06d2|\u0645\u06c1\u06cc\u0646\u06c1|\u0645\u0627\u06c1|\u0633\u0627\u0644|\u062a\u0646\u062e\u0648\u0627\u06c1|\u0633\u06cc\u0644\u0631\u06cc|\u0622\u062e\u0631|\u0628\u0639\u062f|\u062c\u0644\u062f|\u067e\u06c1\u0644\u06d2|\u0639\u06cc\u062f|\u0628\u0648\u0646\u0633|salary|week|month|year", re.I)
# Short answers that turn into an offer when the caller also names a day or amount.
SHORT_ANSWERS = {Intent.AGREE, Intent.DISAGREE, Intent.INSTALMENTS, Intent.UNCLEAR, Intent.GOODBYE}


class JsonModel(Protocol):
    """Any LLM client that can return JSON matching a schema."""

    async def ask_json(self, messages: list[dict], schema: dict) -> dict: ...

    async def warm_up(self, messages: list[dict], schema: dict) -> None: ...


class Interpreter:
    def __init__(self, model: JsonModel, call: CallInfo) -> None:
        self.model = model
        self.call = call

    async def warm_up(self) -> None:
        """Load the model while the greeting plays, so the first reply is quick."""
        await self.model.warm_up([self._instructions(CallState())], UNDERSTANDING_SCHEMA)

    async def understand(self, caller_text: str, history: list[dict], state: CallState) -> Understanding:
        turns = self._model_history(history, caller_text)
        result = await self.model.ask_json([self._instructions(state), *turns], UNDERSTANDING_SCHEMA)
        amount = self._checked_amount(result["amount"], caller_text)
        day = self._checked_day(result["day"], caller_text)
        answer = result["answer"].strip()
        intent = self._checked_intent(Intent(result["intent"]), amount, day, caller_text)
        is_question = asks_question(caller_text) or asks_for_something(caller_text) or "؟" in caller_text
        if intent == Intent.QUESTION and not is_question and (not answer or len(caller_text.split()) <= 3):
            # Garbled speech ("digi drsti"): the LLM invents a question and answers it.
            intent = Intent.AGREE if agrees(caller_text) else Intent.UNCLEAR
        return Understanding(intent, amount, day, answer)

    @staticmethod
    def _model_history(history: list[dict], caller_text: str) -> list[dict]:
        """End with exactly the caller turn being answered.

        A pause or background music can split one caller turn into several messages,
        and the LLM reads only the last one ("gi brosi", then "moseeqi").
        """
        earlier = list(history)
        while earlier and earlier[-1]["role"] == "user":
            earlier.pop()
        turns = [*earlier, {"role": "user", "content": caller_text}]
        return turns[-HISTORY_LENGTH:]

    def _instructions(self, state: CallState) -> dict:
        return {"role": "system", "content": build_prompt(self.call, state)}

    def _checked_amount(self, llm_amount: int | None, caller_text: str) -> int | None:
        """Trust an amount only when the caller really mentioned one."""
        spoken = offered_amount(caller_text, self.call.loan_left)
        if spoken is not None:
            return spoken or None
        return llm_amount if llm_amount and PAYMENT_WORDS.search(caller_text) else None

    @staticmethod
    def _checked_day(llm_day: str | None, caller_text: str) -> str | None:
        """Trust a day only when the caller really offered it."""
        spoken = offered_day(caller_text)
        if spoken or not llm_day or mentioned_days(llm_day):
            return spoken  # Exact days are read in code, so the LLM cannot invent one.
        words = [word for word in llm_day.split() if len(word) > 2]
        if URDU_LETTERS.search(caller_text) and not any(word in caller_text for word in words):
            return None
        day = re.sub(r"\s+(?:کو|تک)$", "", llm_day.strip())
        return day if VAGUE_DAY.search(day) else None

    @staticmethod
    def _checked_intent(intent: Intent, amount: int | None, day: str | None, caller_text: str) -> Intent:
        if intent == Intent.OFFER_PAYMENT and amount and asks_remaining(caller_text):
            return Intent.QUESTION  # "If I pay 5000, how much is left?"
        if intent in SHORT_ANSWERS and (amount or day):
            intent = Intent.OFFER_PAYMENT  # "Jee, poore" or "nahi, budh ko"
        if intent == Intent.UNCLEAR and agrees(caller_text):
            return Intent.AGREE
        if intent == Intent.OFFER_PAYMENT and sounds_unsure(caller_text):
            return Intent.MAYBE_PAY
        if intent == Intent.OFFER_PAYMENT and not (amount or day) and refuses_only_a_day(caller_text):
            return Intent.DISAGREE
        return intent

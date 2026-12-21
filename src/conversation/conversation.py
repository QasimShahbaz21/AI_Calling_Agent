"""Run one call: check the name, understand each turn, and reply.

Every caller turn goes through reply(), from top to bottom:
1. Ignore background noise.
2. Until the name is confirmed, only talk about the name.
3. If a payment was just read back, a clear yes confirms it.
4. Otherwise the Interpreter (LLM) says what the caller means,
   and ReplyRules (plain code) chooses the reply.
"""

import logging
from copy import deepcopy
from typing import Protocol

from src.conversation.models import CallInfo, CallReply, CallState, Intent, Understanding
from src.conversation.phrases import GOODBYE, SAY_AGAIN, Phrases
from src.conversation.reply_rules import MAX_UNCLEAR, ReplyRules
from src.understanding.amounts import offered_amount
from src.understanding.days import fix_misheard_day, offered_day
from src.understanding.identity import identity_answer
from src.understanding.short_replies import agrees, asks_question, is_noise, normalize, says_goodbye

logger = logging.getLogger(__name__)


class CallerInterpreter(Protocol):
    """Anything that can work out what a caller turn means."""

    async def understand(self, caller_text: str, history: list[dict], state: CallState) -> Understanding: ...

    async def warm_up(self) -> None: ...


class Conversation:
    def __init__(self, call: CallInfo, interpreter: CallerInterpreter) -> None:
        self.call = call
        self.interpreter = interpreter
        self.say = Phrases(call)
        self.rules = ReplyRules(call, self.say)
        self.state = CallState()

    def start(self) -> CallReply:
        """Begin a new call. The greeting does not mention the loan."""
        self.state = CallState()
        return CallReply(self.say.greeting())

    async def warm_up(self) -> None:
        await self.interpreter.warm_up()

    def check_in(self) -> str:
        """Return what to say when the caller is silent."""
        if self.state.waiting_for_yes:
            # A yes to "can you hear me?" would be mistaken for a yes to the read-back.
            return f"ہیلو، {self.say.read_back(self.state.promise)}"
        return self.say.check_in(identity_confirmed=self.state.identity_confirmed)

    async def reply(self, messages: list[dict]) -> CallReply:
        """Answer the caller's latest turn."""
        history = self._clean_history(messages)
        caller_text = self._latest_caller_text(history)
        # Work on a copy, so a turn the caller interrupts changes nothing.
        state = deepcopy(self.state)
        reply = await self._decide(caller_text, history, state)
        if reply.text:
            state.last_reply = reply.text
        self.state = state
        if reply.end_call:
            logger.info("Call finished: outcome %s, amount %s, day %s",
                        state.outcome, state.promise.amount, state.promise.day)
        return reply

    async def _decide(self, caller_text: str, history: list[dict], state: CallState) -> CallReply:
        if is_noise(caller_text):
            return self._ignore_noise(state)
        if not state.identity_confirmed:
            reply = await self._check_name(caller_text, history, state)
            if reply:
                return reply

        just_confirmed = state.waiting_for_yes and self._accepts_read_back(caller_text, state)
        if just_confirmed:
            self.rules.confirm_promise(state)
            if not asks_question(caller_text):
                return CallReply(f"{self.say.promise_thanks(state.promise)} {GOODBYE}", end_call=True)
        if state.settled and says_goodbye(caller_text):
            return CallReply(GOODBYE, end_call=True)

        caller = await self._understand(caller_text, history, state)
        if just_confirmed:
            # "Yes, and how much did I borrow?" The yes is saved; now answer the question.
            caller = Understanding(Intent.QUESTION, answer=caller.answer)
        logger.info("Caller intent: %s, amount %s, day %s", caller.intent, caller.amount, caller.day)
        return self.rules.reply(caller, caller_text, state)

    async def _understand(self, caller_text: str, history: list[dict], state: CallState) -> Understanding:
        try:
            return await self.interpreter.understand(caller_text, history, state)
        except Exception:
            # Ask the caller to repeat; after a few failures the call closes politely.
            logger.exception("Could not understand the caller's turn")
            return Understanding(Intent.UNCLEAR)

    async def _check_name(self, caller_text: str, history: list[dict], state: CallState) -> CallReply | None:
        """Settle who is speaking. None means the name is confirmed and an offer was already made."""
        answer = identity_answer(normalize(caller_text), self.call.names)
        if answer == "uncertain":
            # The name came with extra words ("Qasim se baat ho rahi hai"). Only a clear yes from the LLM counts.
            heard = await self._understand(caller_text, history, state)
            answer = "confirmed" if heard.intent == Intent.AGREE else "unclear"
        if answer == "confirmed":
            state.identity_confirmed, state.unclear_count = True, 0
            already_offered = offered_day(caller_text) or offered_amount(caller_text, self.call.loan_left)
            return None if already_offered else CallReply(self.say.loan_summary())
        if answer == "denied":
            state.outcome = "wrong_person"
            return CallReply(self.say.wrong_person(), end_call=True)
        if answer == "busy":
            state.outcome = "callback_requested"
            return CallReply(f"کوئی بات نہیں۔ {GOODBYE}", end_call=True)
        state.unclear_count += 1
        if state.unclear_count > MAX_UNCLEAR:
            state.outcome = "unclear"
            return CallReply(self.say.name_not_confirmed(), end_call=True)
        return CallReply(self.say.ask_name_again())

    def _accepts_read_back(self, caller_text: str, state: CallState) -> bool:
        """True for a yes that does not change the amount or day."""
        amount = offered_amount(caller_text, self.call.loan_left)
        day = offered_day(caller_text)
        return (agrees(caller_text)
                and amount in (None, state.promise.amount)
                and day in (None, state.promise.day))

    def _ignore_noise(self, state: CallState) -> CallReply:
        """Say nothing the first time; one noisy transcript is usually background music."""
        state.unclear_count += 1
        if state.unclear_count == 1:
            return CallReply("")
        if state.unclear_count > MAX_UNCLEAR:
            state.outcome = "unclear"
            return CallReply(self.say.cannot_hear(), end_call=True)
        return CallReply(SAY_AGAIN)

    @staticmethod
    def _clean_history(messages: list[dict]) -> list[dict]:
        """Keep only spoken messages and repair common mishearings."""
        history = []
        for message in messages:
            role, text = message.get("role"), message.get("content")
            if role == "user" and text:
                history.append({"role": role, "content": fix_misheard_day(text)})
            elif role == "assistant" and text:
                history.append({"role": role, "content": text})
        return history

    @staticmethod
    def _latest_caller_text(history: list[dict]) -> str:
        """Join what the caller said since the last reply; a pause can split one sentence."""
        parts = []
        for message in reversed(history):
            if message["role"] == "assistant":
                break
            parts.insert(0, message["content"])
        spoken = [part for part in parts if not is_noise(part)]
        return " ".join(spoken or parts[-1:])

"""Run one call with the LLM as the brain.

The LLM understands the caller, decides what to say, and decides when the call ends.
The code around it only does what an LLM cannot do well:
- keep the call state between turns (and throw away a turn the caller interrupted),
- speak digits as Urdu words,
- write the result of the call,
- report anything that looks wrong. Reports are logged and saved, never used to block a reply.

It has the same public methods as Conversation, so the voice pipeline and the checks use either.
"""

import json
import logging
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from src.conversation.conversation import Conversation
from src.conversation.interpreter import Interpreter, JsonModel
from src.conversation.llm_prompt import LLM_SCHEMA, PROMPT_VERSION
from src.conversation.models import CallInfo, CallReply, CallState, Promise
from src.conversation.phrases import GOODBYE, SAY_AGAIN, Phrases
from src.conversation.reply_rules import MAX_UNCLEAR
from src.understanding.amounts import find_amounts, urdu_amount
from src.understanding.short_replies import is_noise

logger = logging.getLogger(__name__)

# Urdu script plus the JSON around it needs more room than the 300 tokens the classifier uses.
LLM_MAX_TOKENS = 450
MAX_CALLER_CHARS = 400
MAX_TURNS = 40  # A call that has not ended by now is stuck; close it politely.
LOAN_WORDS = re.compile(r"قرض|ادائیگی|رقم|روپے|ہزار|لاکھ")
ROMAN_WORDS = re.compile(r"[A-Za-z]{3,}")


class LlmConversation:
    def __init__(
        self, call: CallInfo, model: JsonModel, system_prompt: str, call_log: Path | None = None,
    ) -> None:
        self.call = call
        self.model = model
        self.system_prompt = system_prompt
        self.call_log = call_log
        self.say = Phrases(call)  # Only the greeting and the fixed fallback lines.
        self.state = CallState()
        self.violations: list[dict] = []
        self.transcript: list[dict] = []
        self.started = datetime.now(timezone.utc)
        self._result_written = False

    def start(self) -> CallReply:
        """Begin a new call. The greeting is fixed so it can play while the model loads."""
        self.state = CallState()
        self.violations, self.transcript = [], []
        self.started = datetime.now(timezone.utc)
        self._result_written = False
        greeting = self.say.greeting()
        self.transcript.append({"caller": "", "agent": greeting, "heard": ""})
        return CallReply(greeting)

    async def warm_up(self) -> None:
        """Load the model and cache the instructions while the greeting plays."""
        await self.model.warm_up([{"role": "system", "content": self.system_prompt}], LLM_SCHEMA)

    def check_in(self) -> str:
        """Return what to say when the caller is silent: the last question again."""
        last = self.state.last_reply or self.say.greeting()
        questions = re.findall(r"[^۔؟?!]+[؟?]", last)
        return f"ہیلو، {questions[-1].strip()}" if questions else "ہیلو، کیا آپ کو میری آواز آ رہی ہے؟"

    async def reply(self, messages: list[dict]) -> CallReply:
        """Answer the caller's latest turn."""
        history = Conversation._clean_history(messages)
        caller_text = " ".join(Conversation._latest_caller_text(history).split())[:MAX_CALLER_CHARS]
        # Work on a copy, so a turn the caller interrupts changes nothing.
        state = deepcopy(self.state)
        if is_noise(caller_text):
            reply = self._ignore_noise(state)
            return self._keep(reply, state)
        try:
            result = await self.model.ask_json(
                self._model_messages(history, caller_text, state), LLM_SCHEMA, max_tokens=LLM_MAX_TOKENS,
            )
        except Exception:
            logger.exception("The LLM could not answer the caller's turn")
            return self._keep(self._model_failed(state), state)
        return self._commit(result, caller_text, state)

    def _keep(self, reply: CallReply, state: CallState) -> CallReply:
        """Adopt the new state, and save the result when this reply ends the call."""
        self.state = state
        if reply.end_call:
            self.finish()
        return reply

    def finish(self, outcome: str = "interrupted") -> None:
        """Save what the call achieved. Safe to call from anywhere, any number of times: it writes once.

        The outcome is used only when the call ended before the LLM reached one (a hang-up, silence, Ctrl+C).
        """
        if self._result_written:
            return
        self._result_written = True
        if self.state.outcome == "ongoing":
            self.state.outcome = outcome
        self._write_result(self.state)

    # Talking to the model

    def _model_messages(self, history: list[dict], caller_text: str, state: CallState) -> list[dict]:
        """The fixed instructions first, so the server can reuse its cache; the changing state goes last."""
        turns = Interpreter._model_history(history, caller_text)
        status = json.dumps({
            "identity_confirmed": state.identity_confirmed,
            "promise_amount": state.promise.amount,
            "promise_day": state.promise.day,
            "promise_confirmed": state.promise.confirmed,
            "awaiting_confirmation": state.waiting_for_yes,
            "outcome": state.outcome,
            "turn": state.times_seen["turns"] + 1,
            "unclear_in_a_row": state.unclear_count,
        }, ensure_ascii=False, separators=(",", ":"))
        latest = {"role": "user", "content": f"[state] {status}\n[caller] {caller_text}"}
        return [{"role": "system", "content": self.system_prompt}, *turns[:-1], latest]

    # Recording what the LLM decided

    def _commit(self, result: dict, caller_text: str, state: CallState) -> CallReply:
        """Copy the LLM's decisions into the call state. Nothing here waits, so it is never half-done."""
        before = state
        state = deepcopy(before)
        say = speakable(result["say"]) or SAY_AGAIN
        problems = self._audit(result, result["say"], caller_text, before)

        previous = before.promise
        amount, day = result["promise_amount"], result["promise_day"]
        confirmed = bool(result["promise_confirmed"])
        if confirmed and not before.waiting_for_yes and not previous.confirmed:
            # The lender acts on this record, so a promise nobody was asked to confirm is not recorded as one.
            confirmed = False
            problems.append("promise_confirmed_without_a_read_back (recorded as not confirmed)")
        if previous.confirmed and amount is None and day is None:
            promise = previous  # Later turns keep the promise that was already agreed.
        else:
            promise = Promise(amount, day, confirmed)
        state.identity_confirmed = result["identity_confirmed"]
        state.promise = promise
        state.waiting_for_yes = result["awaiting_confirmation"] and not promise.confirmed
        state.settled = promise.confirmed
        state.outcome = result["outcome"]
        if promise.confirmed and state.outcome == "ongoing":
            state.outcome = "promise_to_pay"
        if state.outcome == "promise_to_pay" and not promise.confirmed:
            state.outcome = "undecided"  # Discussed, never confirmed.
        state.unclear_count = 0 if result["heard_clearly"] else before.unclear_count + 1
        state.times_seen["turns"] += 1
        state.last_reply = say

        end_call = bool(result["end_call"])
        if end_call and re.search(r"[؟?]", say):
            # The reply asks something and also hangs up: the caller could never answer. Keep the line open.
            end_call = False
            problems.append("asked_a_question_and_ended_the_call (kept the call open)")
        if state.times_seen["turns"] >= MAX_TURNS and not end_call:
            end_call, say = True, f"{say} {GOODBYE}"
            problems.append("turn_limit_reached")
        for problem in problems:
            logger.warning("Check this reply: %s | caller: %s | agent: %s", problem, caller_text, say)
            self.violations.append({
                "turn": state.times_seen["turns"], "problem": problem, "caller": caller_text, "agent": say,
            })
        self.transcript.append({"caller": caller_text, "agent": say, "heard": result["heard"]})
        self.state = state
        logger.info("Heard: %s | outcome %s, amount %s, day %s",
                    result["heard"], state.outcome, promise.amount, promise.day)
        if end_call:
            logger.info("Call finished: outcome %s, amount %s, day %s", state.outcome, promise.amount, promise.day)
            self.finish()
        return CallReply(say, end_call=end_call, on_hold=bool(result["on_hold"]))

    def _ignore_noise(self, state: CallState) -> CallReply:
        """Say nothing the first time; one noisy transcript is usually background music."""
        state.unclear_count += 1
        if state.unclear_count == 1:
            return CallReply("")
        if state.unclear_count > MAX_UNCLEAR:
            state.outcome = "unclear"
            return CallReply(self.say.cannot_hear(), end_call=True)
        return CallReply(SAY_AGAIN)

    def _model_failed(self, state: CallState) -> CallReply:
        """The LLM did not answer in time. Ask the caller to repeat; after a few failures close politely."""
        state.unclear_count += 1
        if state.unclear_count > MAX_UNCLEAR:
            state.outcome = "unclear"
            return CallReply(self.say.cannot_hear(), end_call=True)
        return CallReply(SAY_AGAIN)

    def _audit(self, result: dict, raw_say: str, caller_text: str, before: CallState) -> list[str]:
        """Return what looks wrong with this turn. The reply is spoken either way."""
        problems = []
        left, borrowed = self.call.loan_left, self.call.loan_borrowed
        known = {left, borrowed, result["promise_amount"], *find_amounts(caller_text)}
        if left is not None and borrowed is not None:
            known.add(borrowed - left)
        if left is not None and result["promise_amount"] is not None:
            known.add(left - result["promise_amount"])
        if left is not None:
            # What would remain after any amount that was discussed.
            known.update(left - amount for amount in {before.promise.amount, *find_amounts(caller_text)} if amount)
        strange = [amount for amount in find_amounts(raw_say) if amount not in known]
        if strange:
            problems.append(f"amount_not_in_the_facts: {strange}")
        if not before.identity_confirmed and not result["identity_confirmed"] and LOAN_WORDS.search(raw_say):
            problems.append("loan_talk_before_identity_confirmed")
        if before.identity_confirmed and not result["identity_confirmed"] and result["outcome"] != "wrong_person":
            problems.append("identity_confirmation_withdrawn")
        if ROMAN_WORDS.search(raw_say):
            problems.append("roman_letters_in_the_reply")
        return problems

    def _write_result(self, state: CallState) -> None:
        """Save what the call achieved, one line per call, for the people who follow up."""
        if self.call_log is None:
            return
        record = {
            "customer_id": self.call.customer_id,
            "customer_name": self.call.customer_name,
            "started": self.started.isoformat(timespec="seconds"),
            "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "outcome": state.outcome,
            "promise": {"amount": state.promise.amount, "day": state.promise.day, "confirmed": state.promise.confirmed},
            "identity_confirmed": state.identity_confirmed,
            "turns": state.times_seen["turns"],
            "model": getattr(self.model, "model", ""),
            "prompt_version": PROMPT_VERSION,
            "problems": self.violations,
            "transcript": self.transcript,
        }
        try:
            self.call_log.parent.mkdir(parents=True, exist_ok=True)
            with self.call_log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("Could not save the result of the call")


def speakable(text: str) -> str:
    """Prepare the reply for the voice: no markdown, and digits as Urdu words (12000 -> بارہ ہزار)."""
    text = re.sub(r"[*_#`>\[\]{}]", "", text)

    def words(match: re.Match) -> str:
        number = int(match.group().replace(",", ""))
        return urdu_amount(number) if number < 100_000_000 else match.group()

    return re.sub(r"\d[\d,]*", words, text).strip()

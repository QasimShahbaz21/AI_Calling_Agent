"""Choose the reply for each caller intent.

To support a new situation: add it to Intent, describe it in prompt.py, write one
method here, and list that method in self.rules.
"""

from src.conversation.answer_guard import safe_answer
from src.conversation.models import CallInfo, CallReply, CallState, Intent, Promise, Understanding
from src.conversation.phrases import ANYTHING_ELSE, GOODBYE, Phrases
from src.understanding.amounts import find_amounts, names_several_amounts
from src.understanding.days import is_exact_day, is_far_away, offered_days
from src.understanding.identity import denies_identity
from src.understanding.short_replies import asks_question, normalize, refuses_only_a_day

MAX_UNCLEAR = 2
MAX_OFF_TOPIC = 3
MAX_COMPLAINTS = 2


class ReplyRules:
    def __init__(self, call: CallInfo, phrases: Phrases) -> None:
        self.call = call
        self.say = phrases
        self.rules = {
            Intent.OFFER_PAYMENT: self._offer_payment,
            Intent.MAYBE_PAY: self._maybe_pay,
            Intent.INSTALMENTS: self._instalments,
            Intent.AGREE: self._agree,
            Intent.DISAGREE: self._disagree,
            Intent.CANNOT_PAY: self._cannot_pay,
            Intent.REFUSE: self._refuse,
            Intent.ALREADY_PAID: self._already_paid,
            Intent.DISPUTE: self._dispute,
            Intent.AGREED_WITH_LENDER: self._agreed_with_lender,
            Intent.QUESTION: self._question,
            Intent.OFF_TOPIC: self._off_topic,
            Intent.COMPLAINT: self._complaint,
            Intent.WANTS_HUMAN: self._wants_human,
            Intent.CALL_LATER: self._call_later,
            Intent.STOP_CALLING: self._stop_calling,
            Intent.WAIT: self._wait,
            Intent.REPEAT: self._repeat,
            Intent.WRONG_PERSON: self._wrong_person,
            Intent.GOODBYE: self._goodbye,
            Intent.UNCLEAR: self._unclear,
        }

    def reply(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        """Return the reply and update the call state."""
        if state.waiting_for_yes and caller.intent == Intent.OFF_TOPIC and not asks_question(caller_text):
            caller = Understanding(Intent.UNCLEAR)  # A misheard yes or no, not a new subject.
        if caller.intent != Intent.UNCLEAR:
            state.unclear_count = 0
        state.times_seen[caller.intent] += 1
        return self.rules[caller.intent](caller, caller_text, state)

    def confirm_promise(self, state: CallState) -> None:
        """The caller said yes to the read-back."""
        state.promise.confirmed = True
        state.waiting_for_yes = False
        state.settled = True
        state.unclear_count = 0
        state.outcome = "promise_to_pay"

    def next_question(self, state: CallState) -> str:
        """Return the question that is still open."""
        if state.settled:
            return ANYTHING_ELSE
        if state.waiting_for_yes:
            return self.say.read_back(state.promise)
        return self.say.ask_day(state.promise)

    # Payment

    def _offer_payment(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if names_several_amounts(caller_text) or len(set(offered_days(caller_text))) > 1:
            return CallReply(self.say.one_payment_at_a_time())  # Two payments would blur into one promise.
        previous = state.promise
        promise = Promise(caller.amount or previous.amount, caller.day or previous.day)
        if previous.confirmed and (promise.amount, promise.day) == (previous.amount, previous.day):
            return CallReply(ANYTHING_ELSE)  # The caller only repeated the agreed promise.
        self._forget_promise(state)
        state.promise = promise

        note = ""
        if self.call.loan_left and promise.amount and promise.amount > self.call.loan_left:
            promise.amount = self.call.loan_left
            note = self.say.too_much() + " "
        if not promise.day:
            return CallReply(note + self.say.ask_day(promise))
        if not is_exact_day(promise.day) and self._first_time("vague_day", state):
            ask = self.say.ask_earlier if is_far_away(promise.day) else self.say.ask_exact_day
            return CallReply(note + ask(promise.day))
        if not promise.amount:
            if not self.call.loan_left:
                return CallReply(self.say.ask_amount(promise.day))
            promise.amount = self.call.loan_left  # A day alone means the whole balance.
        state.waiting_for_yes = True
        return CallReply(note + self.say.read_back(promise))

    def _maybe_pay(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._forget_promise(state, outcome="undecided")
        if state.times_seen[Intent.MAYBE_PAY] == 1:
            return CallReply(self.say.ask_certain_day())
        return CallReply(self.say.leave_undecided(), end_call=True)

    def _instalments(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._forget_promise(state)
        return CallReply(self.say.instalments())

    def _cannot_pay(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._forget_promise(state, outcome="unable_to_pay")
        if state.times_seen[Intent.CANNOT_PAY] == 1:
            return CallReply(self.say.sorry_cannot_pay())
        return CallReply(self.say.accept_cannot_pay(), end_call=True)

    def _refuse(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if refuses_only_a_day(caller_text):
            return self._ask_other_day(state)
        self._forget_promise(state, outcome="refused")
        if state.times_seen[Intent.REFUSE] == 1:
            return CallReply(self.say.ask_why_refused())
        return CallReply(self.say.accept_refusal(), end_call=True)

    # Things only the lender can settle

    def _already_paid(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._forget_promise(state, outcome="already_paid")
        return self._send_to_lender(Intent.ALREADY_PAID, self.say.already_paid(), state)

    def _dispute(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._forget_promise(state, outcome="disputed")
        return self._send_to_lender(Intent.DISPUTE, self.say.dispute(), state)

    def _agreed_with_lender(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._forget_promise(state, outcome="agreed_with_lender")
        return self._send_to_lender(Intent.AGREED_WITH_LENDER, self.say.agreed_with_lender(), state)

    def _wants_human(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._set_outcome(state, "human_requested")
        return self._send_to_lender(Intent.WANTS_HUMAN, self.say.wants_human(), state)

    def _send_to_lender(self, intent: Intent, explanation: str, state: CallState) -> CallReply:
        """Explain once that the lender must handle this; the second time, close politely."""
        state.settled, state.waiting_for_yes = True, False
        if state.times_seen[intent] == 1:
            return CallReply(explanation)
        return CallReply(self.say.check_with_lender(), end_call=True)

    # Short answers

    def _agree(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if state.settled:
            return CallReply(self.say.go_ahead())
        if state.waiting_for_yes:
            return CallReply(self.say.read_back(state.promise))  # The yes was not clear enough.
        if state.promise.day:
            return self._offer_payment(caller, caller_text, state)  # Keep the day already given.
        return CallReply(f"جی، {self.say.ask_amount_and_day()}")

    def _disagree(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if state.settled:
            return CallReply(GOODBYE, end_call=True)  # "Anything else?" "No."
        if state.waiting_for_yes or refuses_only_a_day(caller_text):
            return self._ask_other_day(state)
        if state.promise.day:
            # "Can you name an exact day?" "No." Keep the day the caller gave.
            return self._offer_payment(caller, caller_text, state)
        if state.times_seen[Intent.REFUSE]:
            return CallReply(self.say.accept_refusal(), end_call=True)
        state.times_seen[Intent.CANNOT_PAY] += 1
        return self._cannot_pay(caller, caller_text, state)

    def _goodbye(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if state.settled or state.times_seen[Intent.GOODBYE] > 1 or "حافظ" in caller_text:
            return CallReply(GOODBYE, end_call=True)
        return CallReply(self.next_question(state))

    # Questions and other talk

    def _question(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        return CallReply(f"{self._answer(caller, caller_text)} {self.next_question(state)}")

    def _answer(self, caller: Understanding, caller_text: str) -> str:
        """Code states every amount; the LLM only words the other answers."""
        left = self.call.loan_left
        if left and caller.amount and caller.amount < left:
            return self.say.left_after(caller.amount)  # "If I pay 5000, how much is left?"
        if left and find_amounts(caller.answer):
            return self.say.loan_facts(caller_text)  # Only the fact that was asked about.
        return safe_answer(caller.answer, self.call, caller_text) or self.say.unknown_answer()

    def _off_topic(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if state.times_seen[Intent.OFF_TOPIC] > MAX_OFF_TOPIC:
            return CallReply(f"{self.say.off_topic()} {GOODBYE}", end_call=True)
        return CallReply(f"{self.say.off_topic()} {self.next_question(state)}")

    def _complaint(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if state.times_seen[Intent.COMPLAINT] > MAX_COMPLAINTS:
            return CallReply(f"{self.say.sorry_for_trouble()} {GOODBYE}", end_call=True)
        return CallReply(f"{self.say.sorry_for_trouble()} {self.next_question(state)}")

    # Managing the call

    def _call_later(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._set_outcome(state, "callback_requested")
        return CallReply(self.say.call_later(), end_call=True)

    def _stop_calling(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        self._set_outcome(state, "stopped")
        return CallReply(self.say.stop_calling(), end_call=True)

    def _wait(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        return CallReply(self.say.waiting(), on_hold=True)

    def _repeat(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        return CallReply(state.last_reply or self.next_question(state))

    def _wrong_person(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        if not denies_identity(normalize(caller_text), self.call.names):
            return CallReply(self.next_question(state))  # The LLM may read "not now" as "not me".
        self._forget_promise(state, outcome="wrong_person")
        return CallReply(self.say.wrong_person(), end_call=True)

    def _unclear(self, caller: Understanding, caller_text: str, state: CallState) -> CallReply:
        state.unclear_count += 1
        if state.unclear_count > MAX_UNCLEAR:
            self._set_outcome(state, "unclear")
            return CallReply(self.say.cannot_hear(), end_call=True)
        if state.waiting_for_yes:
            return CallReply(self.say.ask_yes_or_no(state.promise))
        return CallReply(f"{self.say.not_clear()} {self.next_question(state)}")

    # Helpers

    def _ask_other_day(self, state: CallState) -> CallReply:
        amount = state.promise.amount
        self._forget_promise(state)
        state.promise.amount = amount
        return CallReply(self.say.ask_other_day())

    @staticmethod
    def _forget_promise(state: CallState, outcome: str = "ongoing") -> None:
        state.promise = Promise()
        state.waiting_for_yes = state.settled = False
        state.outcome = outcome

    @staticmethod
    def _set_outcome(state: CallState, outcome: str) -> None:
        if not state.promise.confirmed:  # A confirmed promise stays the result of the call.
            state.outcome = outcome

    @staticmethod
    def _first_time(situation: str, state: CallState) -> bool:
        state.times_seen[situation] += 1
        return state.times_seen[situation] == 1

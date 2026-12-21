"""The small data types shared by the conversation code."""

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum


class Intent(StrEnum):
    """What the caller wants. The LLM picks one of these for every caller turn."""

    OFFER_PAYMENT = "offer_payment"
    MAYBE_PAY = "maybe_pay"
    INSTALMENTS = "instalments"
    AGREE = "agree"
    DISAGREE = "disagree"
    CANNOT_PAY = "cannot_pay"
    REFUSE = "refuse"
    ALREADY_PAID = "already_paid"
    DISPUTE = "dispute"
    AGREED_WITH_LENDER = "agreed_with_lender"
    QUESTION = "question"
    OFF_TOPIC = "off_topic"
    COMPLAINT = "complaint"
    WANTS_HUMAN = "wants_human"
    CALL_LATER = "call_later"
    STOP_CALLING = "stop_calling"
    WAIT = "wait"
    REPEAT = "repeat"
    WRONG_PERSON = "wrong_person"
    GOODBYE = "goodbye"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class CallInfo:
    """Facts about this call. They never change while the call runs."""

    customer_name: str
    lender_name: str
    agent_name: str
    loan_left: int | None = None
    loan_borrowed: int | None = None
    due_date: str = ""
    other_names: tuple[str, ...] = ()
    company_facts: str = ""  # Public facts about the lender, written by hand in company.md.
    customer_id: str = ""
    days_overdue: int | None = None

    def __post_init__(self) -> None:
        for label in ("customer_name", "lender_name", "agent_name"):
            if not getattr(self, label).strip():
                raise ValueError(f"{label} must be provided")

    @property
    def names(self) -> set[str]:
        """Every spelling of the customer's name, for matching what the caller says."""
        return {name.casefold() for name in (self.customer_name, *self.other_names) if name}


@dataclass(frozen=True)
class Understanding:
    """What one caller turn means."""

    intent: Intent
    amount: int | None = None
    day: str | None = None
    answer: str = ""  # Written by the LLM, only for questions.


@dataclass
class Promise:
    """The payment being discussed. It counts only once confirmed is True."""

    amount: int | None = None
    day: str | None = None
    confirmed: bool = False


@dataclass
class CallState:
    """Everything the assistant remembers during one call."""

    identity_confirmed: bool = False
    promise: Promise = field(default_factory=Promise)
    waiting_for_yes: bool = False  # The promise was read back; the next "yes" confirms it.
    settled: bool = False  # Nothing is left to ask, so a goodbye ends the call.
    outcome: str = "ongoing"
    unclear_count: int = 0
    last_reply: str = ""
    times_seen: Counter = field(default_factory=Counter)  # How often each situation came up.


@dataclass(frozen=True)
class CallReply:
    """What to say next, and whether to hang up afterwards."""

    text: str
    end_call: bool = False
    on_hold: bool = False  # The caller asked us to wait, so allow a longer silence.

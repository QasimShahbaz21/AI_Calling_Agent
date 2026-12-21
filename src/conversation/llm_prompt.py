"""Fill the call-agent prompt template for one customer, and describe the JSON the LLM must return."""

import re
from datetime import date
from pathlib import Path

from src.conversation.models import CallInfo

PROMPT_VERSION = "2026-12-21.1"

OUTCOMES = [
    "ongoing", "promise_to_pay", "undecided", "unable_to_pay", "refused", "already_paid", "disputed",
    "agreed_with_lender", "human_requested", "callback_requested", "stopped", "wrong_person", "unclear",
]

# The fields are listed in the order the LLM writes them: whether the caller confirmed, then the reply,
# then the fields that describe the reply it just wrote (so they match it).
LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "heard": {"type": "string"},
        "heard_clearly": {"type": "boolean"},
        "identity_confirmed": {"type": "boolean"},
        "promise_confirmed": {"type": "boolean"},
        "say": {"type": "string"},
        "promise_amount": {"type": ["integer", "null"], "minimum": 0},
        "promise_day": {"type": ["string", "null"]},
        "awaiting_confirmation": {"type": "boolean"},
        "outcome": {"type": "string", "enum": OUTCOMES},
        "end_call": {"type": "boolean"},
        "on_hold": {"type": "boolean"},
    },
    "required": [
        "heard", "heard_clearly", "identity_confirmed", "promise_confirmed", "say", "promise_amount",
        "promise_day", "awaiting_confirmation", "outcome", "end_call", "on_hold",
    ],
    "additionalProperties": False,
}

PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def load_template(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"Missing prompt template: {path}")
    return path.read_text(encoding="utf-8-sig")


def build_system_prompt(call: CallInfo, template: str, today: date | None = None) -> str:
    """Return the full instructions for one call. Nothing about a customer lives in the template itself."""
    values = {
        "agent_name": call.agent_name,
        "lender_name": call.lender_name,
        "customer_name": call.customer_name,
        "loan_block": loan_block(call, today or date.today()),
        "company_facts": call.company_facts or "(no company facts were provided)",
    }
    prompt = PLACEHOLDER.sub(lambda match: values.get(match.group(1), match.group(0)), template)
    unknown = sorted({name for name in PLACEHOLDER.findall(prompt)})
    if unknown:
        raise ValueError(f"The prompt template uses unknown placeholders: {', '.join(unknown)}")
    return prompt


def loan_block(call: CallInfo, today: date) -> str:
    """The customer's facts, one per line. Missing values are written as unknown, never left out."""
    lines = [
        f"- Customer's name, as you should say it: {call.customer_name}",
        f"- The name may also be heard or written as: {', '.join(sorted(call.names)) or 'no other spelling'}",
        f"- Today: {today.isoformat()} ({today.strftime('%A')})",
        f"- Amount borrowed: {_rupees(call.loan_borrowed)}",
        f"- Amount still to repay (the balance): {_rupees(call.loan_left)}",
    ]
    if call.loan_borrowed is not None and call.loan_left is not None:
        lines.append(f"- Amount already repaid: {_rupees(call.loan_borrowed - call.loan_left)}")
    lines.append(f"- Due date: {call.due_date or 'unknown (ask the customer when they can pay)'}")
    if call.days_overdue is not None:
        lines.append(f"- Days overdue: {call.days_overdue}")
    return "\n".join(lines)


def _rupees(value: int | None) -> str:
    return "unknown" if value is None else f"{value} rupees"

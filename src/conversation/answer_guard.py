"""Remove sentences from an LLM answer that the assistant must never say."""

import re

from src.conversation.models import CallInfo
from src.understanding.amounts import find_amounts
from src.understanding.days import mentioned_days
from src.understanding.short_replies import says_no

SENTENCE = re.compile(r"[^۔؟!?\n]+[۔؟!?]*")
NEVER_SAY = re.compile(r"السلام|خدا حافظ|اللہ حافظ|https?:|www\.|@|\d{5,}|ویب\s*سائٹ|ایپ\b|website")
# Fine only with a "not": "I cannot forgive the loan", "do not share your PIN".
ONLY_WITH_NOT = re.compile(
    r"معاف|منظور|ادا ہو چک|ادا کر چک|ادا کر دی"
    r"|شناختی|پاس ورڈ|او ٹی پی|\bپن\b|\bپین\b"
    # The assistant has no tool to call, send or arrange anything.
    r"|(?:رابطہ|کال|فون|بھیج|بندوبست|انتظام)\S*\s*(?:کروں|کریں|کر دوں|کر دیں|دوں|دیں|کرنا پڑے)\s*(?:گی|گے|گا)"
)
# The assistant speaks as a woman and addresses every customer in the polite form.
GRAMMAR = {
    "سکتی ہیں": "سکتے ہیں", "کر سکتا": "کر سکتی", "رکھتا ہوں": "رکھتی ہوں", "سکتا ہوں": "سکتی ہوں",
    "نہیں رکھتا": "نہیں رکھتی", "یہ کال میں": "اس کال میں",
    # Brand names the model tends to spell by sound.
    "ایسی پیس": "ایزی پیسہ", "ایزی پیس": "ایزی پیسہ", "ایزی پیسہہ": "ایزی پیسہ",
}


def safe_answer(answer: str, call: CallInfo, caller_text: str) -> str:
    """Return the safe part of the answer, or "" when nothing safe is left."""
    for wrong, right in GRAMMAR.items():
        answer = answer.replace(wrong, right)
    known_days = mentioned_days(caller_text) | mentioned_days(call.due_date)
    sentences = [sentence.strip() for sentence in SENTENCE.findall(answer)]
    return " ".join(sentence for sentence in sentences if sentence and _is_safe(sentence, known_days))


def _is_safe(sentence: str, known_days: set[str]) -> bool:
    if sentence.endswith(("؟", "?")):
        return False  # The application asks the questions.
    if NEVER_SAY.search(sentence) or find_amounts(sentence):
        return False  # Amounts are always spoken from phrases.py, never by the LLM.
    if ONLY_WITH_NOT.search(sentence) and not says_no(sentence):
        return False
    return mentioned_days(sentence) <= known_days

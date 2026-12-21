"""Interpret the caller's answer to "am I speaking with the customer?"."""

import re
from typing import Literal

from src.understanding.short_replies import NO as NEGATIVE, YES as AFFIRMATIVE

# "uncertain": the caller said the name plus other words. The LLM may settle it, but only a clear yes counts.
IdentityAnswer = Literal["confirmed", "denied", "busy", "unclear", "uncertain"]

# Wording that shows the caller is someone other than the customer.
RELATIVE = (
    r"\b(bhai|behan|bahan|beta|beti|abbu|ammi|biwi|wife|shohar|husband|dost|walid|walida|wrong|galat|ghalat"
    r"|بھائی|بہن|بیٹا|بیٹی|ابو|امی|بیوی|شوہر|دوست|والد|والدہ|غلط|رانگ)\b"
)
DENIAL = r"\b(main|mein|میں)\s+(woh|wo|وہ)\s+(nahi|nahin|nai|نہیں)\b"
NO = r"(?:nahi|nahin|nai|nhi|not|نہیں)"
BUSY = (
    r"\b(busy|masroof|baad (?:main|mein)|(?:mat|band) kar\w*"
    r"|مصروف|بزی|بعد میں|(?:مت|بند) کر\w*)\b"
)
NOT_HEARD = (
    r"\b(dobara|phir se|repeat|دوبارہ|پھر سے)\b"
    r"|\b(awaz|aawaz|samajh|suna\w*|آواز|سمجھ|سنا\w*)\b.*\b" + NO + r"\b"
)
WHO = r"\b(kaun|kon|who|kis se|کون|کس سے)\b"
OWN_LOAN = r"\b(mera|mere|meri|میرا|میرے|میری)\s+(qarz\w*|loan|qist|قرض\w*|لون|قسط)\b"
SPEAKING = r"(?:hoon|hun|speaking|bol|baat kar|ہوں|بول|بات کر)"
EMPHASIS = r"(?:\s+(?:hi|ہی))?"
HONORIFIC = r"(?:\s+(?:sahib|sahab|صاحب|صاحبہ))?"
INTRODUCTION = r"\b(?:main|mein|میں)\s+(\w+)\s+(?:(?:hi|ہی)\s+)?" + SPEAKING + r"\b"
# The caller talks about the customer, or is fetching them.
THIRD_PERSON = (
    r"\b(woh|wo|un|unka|unki|unke|unko|unhein|bula\w*|hold|minute|"
    r"وہ|ان|انہیں|بلا\w*|ہولڈ|منٹ)\b"
)
FILLER = {"hi", "to", "khud", "abhi", "ہی", "تو", "خود", "ابھی"}


def denies_identity(words: str, names: set[str]) -> bool:
    name = _pattern(names)
    return bool(
        re.search(RELATIVE, words) or re.search(DENIAL, words)
        # "Qasim yahan nahi" denies; "main Qasim hoon, abhi paise nahi" does not.
        or re.search(rf"\b{name}\b(?:[،,]?\s+(?!hoon\b|hun\b|bol\b|ہوں\b|بول\b)\S+){{0,3}}[،,]?\s+{NO}\b", words)
        # "Qasim se to aap ki baat nahi ho rahi"
        or re.search(rf"\b{name}{HONORIFIC}\s+(?:se|سے)\b.*\b(?:baat|بات)\s+{NO}\s+(?:ho|kar|ہو|کر)\b", words)
    )


def identity_answer(words: str, names: set[str]) -> IdentityAnswer:
    """Classify a normalized reply. Only a recognizable yes unlocks loan details."""
    name = _pattern(names)
    if denies_identity(words, names):
        return "denied"
    if re.search(BUSY, words):
        return "busy"
    if re.search(NOT_HEARD, words) or re.search(WHO, words):
        return "unclear"
    introduced = re.search(INTRODUCTION, words)
    if introduced and introduced.group(1) not in names | FILLER:
        if re.search(NEGATIVE, words[:introduced.end(1)]):
            return "denied"  # "Nahi, main Hassan hoon"
        return "unclear"  # "Main Ali bol raha hoon", or a misheard name.
    if (
        introduced
        or re.search(rf"\b(?:main|mein|میں){EMPHASIS}\s+{SPEAKING}\b", words)
        or re.search(rf"\b{name}{HONORIFIC}{EMPHASIS}\s+{SPEAKING}\b", words)
        or re.search(rf"\b{name}{HONORIFIC}\s+(?:se|سے){EMPHASIS}\s+(?:baat|بات)\b", words)
        or re.search(rf"\b(?:baat|بات)\s+{name}{HONORIFIC}\s+(?:se|سے){EMPHASIS}\s+(?:ho|ہو)\b", words)
        or re.search(OWN_LOAN, words)
    ):
        return "confirmed"
    if re.search(NEGATIVE, words):
        return "denied"
    # The name alone is a yes; "Qasim sahib bahar hain" only talks about the customer.
    rest = re.sub(rf"\b{name}{HONORIFIC}\b", "", words)
    if rest != words:
        rest = re.sub(AFFIRMATIVE, "", rest)
        if not re.search(r"\w", rest):
            return "confirmed"
        return "unclear" if re.search(THIRD_PERSON, words) else "uncertain"  # "Qasim se baat ho rahi hai"
    if re.search(THIRD_PERSON, words):
        return "unclear"
    if re.search(AFFIRMATIVE, words) or re.search(r"\b(bol|baat kar|بول|بات کر)\s+(rah\w+|رہ\w+)", words):
        return "confirmed"
    return "unclear"


def _pattern(names: set[str]) -> str:
    return "(?:" + "|".join(re.escape(name) for name in sorted(names)) + ")"

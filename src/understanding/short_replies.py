"""Recognize short answers such as yes, no and goodbye without asking the LLM."""

import re

from src.understanding.days import mentioned_days, offered_day

# Speech recognition often mangles "jee durust": "gi brosi", "digi drsti", "droste".
DURUST = r"d[aeiou]?r[aeiou]?s[aeiou]?t\w*"
YES = (
    rf"\b(jee|ji|jii|g|gi|digi|jiji|yes|yeah|haan|han|hanji|theek|thik|ok|okay|correct|{DURUST}|bilkul|pakka|sahi"
    r"|جی|ہاں|یس|درست\w*|بالکل|بلکل|ٹھیک|پکا|صحیح|اوکے)\b"
)
# A bare "jee" may only mean "go on", so a yes that also asks something needs one of these.
STRONG_YES = (
    rf"\b(yes|haan|han|theek|thik|ok|okay|correct|{DURUST}|bilkul|pakka|sahi"
    r"|ہاں|یس|درست\w*|بالکل|بلکل|ٹھیک|پکا|صحیح|اوکے)\b"
)
NO = r"\b(nahi|nahin|nai|nhi|no|not|mat|lekin|but|نہیں|نہ|مت|لیکن|مگر)\b"
QUESTION = (
    r"\b(kitn\w*|ktn\w*|kya|kia|kab|kaise|kaisay|kyun|kyu|kahan|kaun|kon|kis|what|how|when|why"
    r"|کتن\w*|کیا|کب|کیسے|کیوں|کہاں|کون|کس)\b"
)
# "If I pay 5000, how much will be left?" is a question, not an offer to pay.
ASKS_REMAINING = r"(کتن\w*|kitn\w*)\s+(\S+\s+)?(رہ|باقی|بچ|reh|baqi|bach)"
REQUEST = r"\b(chahiye|chahie|bata\w*|bhej\w*|چاہیے|چاہئے|بتا\w*|بھیج\w*)\b"
ASKS_TO_REPEAT = (
    r"\b(dobara|phir se|repeat|kya kaha|kya matlab|دوبارہ|پھر سے|کیا کہا|کیا مطلب)\b"
    r"|\b(awaz|aawaz|samajh|آواز|سمجھ)\b.*\b(nahi|nahin|nai|نہیں)\b"
)
NOT_SURE = (
    r"\b(agar|agr|shayad|shaid|maybe|koshish|dekhta|dekhte|dekhun"
    r"|اگر|شاید|کوشش|دیکھتا|دیکھتی|دیکھتے|دیکھوں|دیکھیں گے)\b"
    r"|\b(pakka|پکا) (nahi|nahin|نہیں|نہ)\b"
)
STOP_CALL = r"\b(phone|call|baat|فون|کال|بات)\b.*\b(band|mat|بند|مت)\b"
HOLIDAY = r"\b(ch?hutti|چھٹی)\b"
NEVER = r"\b(kabhi|bhi|kuch|کبھی|بھی|کچھ)\b"
FAREWELL = {
    "shukriya", "thanks", "thank", "bas", "nahi", "nahin", "no", "hafiz", "bye", "theek", "ok", "okay", "acha",
    "شکریہ", "بس", "نہیں", "حافظ", "ٹھیک", "اوکے", "تھینکس", "اچھا",
}
FAREWELL_FILLER = {
    "jee", "ji", "haan", "hai", "you", "khuda", "allah", "aur", "kuch", "koi", "sawal", "baat", "aap", "ka", "bohat",
    "جی", "ہاں", "ہے", "خدا", "اللہ", "اور", "کچھ", "کوئی", "سوال", "بات", "آپ", "کا", "بہت",
}
# Whisper writes these for background music or noise.
NOISE = {"moseeqi", "mauseeqi", "music", "موسیقی"}


def normalize(text: str) -> str:
    """Lowercase the text and drop outer punctuation and extra spaces."""
    return " ".join(text.casefold().strip(" .?!،۔؟[]").split())


def is_noise(text: str) -> bool:
    return normalize(text) in NOISE


def says_no(text: str) -> bool:
    return bool(re.search(NO, normalize(text)))


def asks_question(text: str) -> bool:
    return bool(re.search(QUESTION, normalize(text)))


def asks_for_something(text: str) -> bool:
    """"I need a receipt" asks for something without a question word."""
    return bool(re.search(REQUEST, normalize(text)))


def asks_remaining(text: str) -> bool:
    return bool(re.search(ASKS_REMAINING, normalize(text)))


def sounds_unsure(text: str) -> bool:
    return bool(re.search(NOT_SURE, normalize(text)))


def agrees(text: str) -> bool:
    """True for a clear yes to the question the assistant just asked."""
    words = normalize(text)
    if says_no(words) or sounds_unsure(words) or re.search(ASKS_TO_REPEAT, words):
        return False
    return bool(re.search(STRONG_YES if asks_question(words) else YES, words))


def says_goodbye(text: str) -> bool:
    words = set(re.findall(r"\w+", normalize(text)))
    return bool(words & FAREWELL) and words <= FAREWELL | FAREWELL_FILLER


def refuses_only_a_day(text: str) -> bool:
    """'Kal nahi karunga' rules out tomorrow; it is not a refusal to pay."""
    words = normalize(text)
    if not says_no(words) or re.search(STOP_CALL, words) or re.search(NEVER, words) or offered_day(words):
        return False
    return bool(mentioned_days(words) or re.search(HOLIDAY, words))
